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

All six PDF/UA volumes use the `2026-12-25` edition cutoff and build date (measured on the `2026-12-27` final release build). Two default compatible main files ([`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf) and [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf)) are emitted alongside the series and are byte-identical to their respective Volume I files. All six volumes pass PDF/UA-1 with `min_CTM=0.7500`, zero Kangxi radical corruption, and zero orphan wraps.

- **Chinese three-volume total**: **1,012 pages** · `47.39 MiB` (`48,532.5 KiB`) · `764` bookmarks · `8,952` `/Formula` and `/ActualText` nodes · `min_CTM=0.7500` across all volumes
- **English three-volume total**: **1,067 pages** · `40.90 MiB` (`41,880.5 KiB`) · `764` bookmarks · `8,897` `/Formula` and `/ActualText` nodes · `min_CTM=0.7500` across all volumes

| Language & Volume | Output Path | Pages | Size (KiB / B) | Bookmarks (L1/L2/L3) | `/Formula` · `/LBody` | Internal / External Links | `/SourceDigest` | SHA-256 (verified baseline) |
|---|---|---:|---:|---:|---:|---:|---|---|
| Chinese Vol. I (byte-identical to `dist/omni-lm-tutorial.pdf`) | [`dist/omni-lm-tutorial-vol1.pdf`](../dist/omni-lm-tutorial-vol1.pdf) | **450** | `26.82 MiB` (`27,468.0 KiB` / `28,127,224 B`) | `430` (19/115/296) | `4,128` · `682` | `888` / `1,333` | `5b52a85da167` | `87dd7231bfa44d70275500ed620e705aaebb29d0fcafefa1a2098712352cda0a` |
| Chinese Vol. II (Frontiers & Handbooks) | [`dist/omni-lm-tutorial-vol2.pdf`](../dist/omni-lm-tutorial-vol2.pdf) | **253** | `11.21 MiB` (`11,482.6 KiB` / `11,758,213 B`) | `239` (12/74/153) | `1,034` · `407` | `341` / `816` | `2f5654eac5ce` | `d659b17deeb0d35adb8866950917aa813079985dfc02da508cd069cfef5ff251` |
| Chinese Vol. III (Workbook & Reference) | [`dist/omni-lm-tutorial-vol3.pdf`](../dist/omni-lm-tutorial-vol3.pdf) | **309** | `9.36 MiB` (`9,581.9 KiB` / `9,811,897 B`) | `95` (26/25/44) | `3,790` · `650` | `386` / `438` | `651e5f5c5478` | `5e788d75ea08c2b4189b52a43040058eaa17dbe73c08d1405f44354e76b1d836` |
| English Vol. I (byte-identical to `dist/omni-lm-tutorial-en.pdf`) | [`dist/omni-lm-tutorial-en-vol1.pdf`](../dist/omni-lm-tutorial-en-vol1.pdf) | **481** | `23.46 MiB` (`24,025.1 KiB` / `24,601,668 B`) | `430` (19/115/296) | `4,094` · `750` | `872` / `1,341` | `1407c5e003de` | `7eab63466435dd8a047c6ec88a177889d4c8cc7fffdc98bf6665d52421605066` |
| English Vol. II (Frontiers & Handbooks) | [`dist/omni-lm-tutorial-en-vol2.pdf`](../dist/omni-lm-tutorial-en-vol2.pdf) | **267** | `9.08 MiB` (`9,300.6 KiB` / `9,523,805 B`) | `239` (12/74/153) | `1,005` · `400` | `369` / `827` | `97f5396b1207` | `0894d3a81913c0e94fdfd1f8ee2d3f1d99db574b4ea8c8895e4fdd10c9863644` |
| English Vol. III (Workbook & Reference) | [`dist/omni-lm-tutorial-en-vol3.pdf`](../dist/omni-lm-tutorial-en-vol3.pdf) | **319** | `8.35 MiB` (`8,554.8 KiB` / `8,760,154 B`) | `95` (26/25/44) | `3,798` · `652` | `345` / `463` | `26641fe6b70d` | `26c4865d0c677f12f91dad2cd328fbf9c83263990ebf7c84dcb35f15ec4806fc` |

> **Digest & tag note**: `/ActualText` counts match `/Formula` 1:1 in every volume, and `min_CTM=0.7500` holds across all six volumes. `/SourceDigest` identifies the build inputs, and SHA-256 verifies downloaded bytes. After any final rebuild following manuscript edits, record the exact digests measured on the release commit.

## Edition 2.0 physical page inspection log

The physical page numbers below refer to the current verified Edition 2.0 three-volume build (edition date `2026-12-25`, verified `2026-12-27`), counting each volume cover as page `1`. On every release rebuild, log the commit, build date, all six file hashes, page counts, sizes, operating system, browser, fonts, and screen-reader versions; inspect at 100% and 200%. Raster visual inspection verifies static page layout only; live screen-reader testing, accessible reflow, and physical printing remain marked unverified until actually performed.

| Volume & Sampled Physical Pages | Checked Content & Layout Criteria | Visual Raster Check | Screen Reader / Print |
|---|---|---|---|
| Chinese Vol. I `p.272–273` | Ch. 9 native architecture SVG `Fig. 9-ARCH-3` and Eqs. `(9-11)`–`(9-14)` verified for clean margins, crisp glyphs, and zero overlap or clipping | Passed | Unverified |
| Chinese Vol. II `p.104–105` | `HB-00` 47-figure master architecture table and `HB-01` reading guide card verified for balanced column widths and zero horizontal overflow | Passed | Unverified |
| Chinese Vol. III `p.145–146` | `E07` three-color stepped solution cards verified for clear hierarchy, intact inline math, and zero scaling collapse | Passed | Unverified |
| English Vol. I `p.292` | Ch. 9 native English architecture SVG `Figure 9-ARCH-3` verified for legible labels, clean caption spacing, and zero collisions | Passed | Unverified |
| English Vol. II `p.111` | `HB-00` and `HB-01` handbook transition and guide card layout verified for crisp typography, table bounds, and clean link markers | Passed | Unverified |
| English Vol. III `p.15` | Appendix A `Stages 1→2` narrow-column short reference verified for zero orphan line wraps and clean symbol table alignment | Passed | Unverified |

Every sampled page above was visually inspected on rendered rasters with zero line collisions, zero global scaling anomalies (`min_CTM=0.7500` across all six volumes), zero broken SVGs, zero clipped tables, zero orphan wraps, and zero corrupted CJK/Kangxi radical glyphs (`U+2E80–U+2FDF`). For failures, record the page, visible or spoken symptom, reproduction steps, and retest. In a disposable copy, remove one figure description or swap two formula descriptions to confirm that the difference is detectable even when appearance is unchanged. File comparisons alone cannot certify screen-reader usability.
