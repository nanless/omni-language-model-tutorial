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

All six PDF/UA volumes use the `2026-12-25` edition cutoff and build date. Two default compatible main files ([`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf) and [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf)) are emitted alongside the series and are byte-identical to their respective Volume I files.

- **Chinese three-volume total**: **901 pages** · `42.30 MiB` · `735` bookmarks · `7,996` `/Formula` nodes · `min_CTM=0.7500` across all volumes
- **English three-volume total**: **934 pages** · `36.75 MiB` · `735` bookmarks · `8,135` `/Formula` nodes · `min_CTM=0.7500` across all volumes

| Language & Volume | Output Path | Pages | Size | Bookmarks | `/Formula` | `min_CTM` | `/SourceDigest` | SHA-256 (verified baseline) |
|---|---|---:|---:|---:|---:|---:|---|---|
| Chinese Vol. I (byte-identical to `dist/omni-lm-tutorial.pdf`) | [`dist/omni-lm-tutorial-vol1.pdf`](../dist/omni-lm-tutorial-vol1.pdf) | **406** | `24.65 MiB` | `427` | `3,509` | `0.7500` | `f45c1e1349b8` | `b0cdfb86607ef085e644ecd8801a3a0fa264a6357de6d4a968fd3f8a0577dcd7` |
| Chinese Vol. II (Frontiers & Handbooks) | [`dist/omni-lm-tutorial-vol2.pdf`](../dist/omni-lm-tutorial-vol2.pdf) | **219** | `9.06 MiB` | `232` | `973` | `0.7500` | `bcc592507433` | `8a9c94c53aafc70df520e3dd41170c99a2814549b38f82878d7496db0d3059fa` |
| Chinese Vol. III (Workbook & Reference) | [`dist/omni-lm-tutorial-vol3.pdf`](../dist/omni-lm-tutorial-vol3.pdf) | **276** | `8.59 MiB` | `76` | `3,514` | `0.7500` | `364d64e35ea6` | `80dcbb19b3baebf596e3fedb3a99208da0bd7e9236052671f8d46c2ee9c860d9` |
| English Vol. I (byte-identical to `dist/omni-lm-tutorial-en.pdf`) | [`dist/omni-lm-tutorial-en-vol1.pdf`](../dist/omni-lm-tutorial-en-vol1.pdf) | **438** | `21.75 MiB` | `427` | `3,725` | `0.7500` | `b35d7c6e24d5` | `6be15ee33b5542dc1628f275876a0ec5e1ce917d16a14f5a9e43eee3d69f930a` |
| English Vol. II (Frontiers & Handbooks) | [`dist/omni-lm-tutorial-en-vol2.pdf`](../dist/omni-lm-tutorial-en-vol2.pdf) | **226** | `7.57 MiB` | `232` | `939` | `0.7500` | `06db91540f8c` | `8263f3f8deeb9722ed15a25dcdb46a3496abedce4ae1b7726e155e236eec81a9` |
| English Vol. III (Workbook & Reference) | [`dist/omni-lm-tutorial-en-vol3.pdf`](../dist/omni-lm-tutorial-en-vol3.pdf) | **270** | `7.43 MiB` | `76` | `3,471` | `0.7500` | `15ea5874e3a2` | `06f444b58382083958fe4827c2cdebc2bed2631d1f2b6a3e40b0e6030e9fe329` |

> **Digest note**: `/SourceDigest` identifies the build inputs, and SHA-256 verifies downloaded bytes. After any final rebuild following manuscript edits, record the exact digests measured on the release commit.

## Edition 2.0 physical page inspection log

The physical page numbers below refer to the `2026-12-25` Edition 2.0 three-volume build, counting each volume cover as page `1`. On every release rebuild, log the commit, build date, all six file hashes, page counts, sizes, operating system, browser, fonts, and screen-reader versions; inspect at 100% and 200%. Raster visual inspection verifies static page layout only; live screen-reader testing, accessible reflow, and physical printing remain marked unverified until actually performed.

| Volume & Sampled Physical Pages | Checked Content & Layout Criteria | Visual Raster Check | Screen Reader / Print |
|---|---|---|---|
| Chinese Vol. I `p.1` / `p.2` | Cover hierarchy and title typography; p. `2` right-aligned TOC page numbers, dotted leaders, and bookmark target parity | Passed | Unverified |
| Chinese Vol. I `p.114` / `p.200` / `p.355` | `p.114` (§4.1 ASR paradigm prose & inline math), `p.200` (audio reasoning table & dual-panel figure), and `p.355` (§14.4.1 few-step flow-matching distillation & equations) checked for zero clipping or overlap | Passed | Unverified |
| Chinese Vol. II `p.1` / `p.2` / `p.100` / `p.219` | Cover and p. `2` Ch. 17 TOC entry; `p.100` handbook code block and tensor-axis alignment; `p.219` closing page continuity with no orphan truncation | Passed | Unverified |
| Chinese Vol. III `p.1` / `p.2` / `p.3` / `p.75` / `p.200` / `p.276` | Cover, `p.2` Appendices TOC, and `p.3` 23-workbook TOC; `p.75` (`E02-01` problem statement & equations) and `p.200` (numeric solution summary); `p.276` closing red-line review wide table with zero horizontal overflow | Passed | Unverified |
| English Vol. I `p.1` / `p.2` / `p.200` / `p.438` | Cover and TOC dotted leaders; `p.200` (A800/A100 `sm_80` quantization table & prose); `p.438` closing Ch. 16 takeaway and CLI verification command without broken wraps | Passed | Unverified |
| English Vol. II `p.1` / `p.2` / `p.100` / `p.226` | Cover and p. `2` Part VI TOC; `p.100` (`SplitResidualVectorQuantizer.forward()` code anatomy); `p.226` closing page continuity and chapter back-references | Passed | Unverified |
| English Vol. III `p.1` / `p.2` / `p.3` / `p.5–6` / `p.150` / `p.270` | Cover, `p.2` Appendices TOC, and `p.3` 23-workbook TOC; `p.5–6` (Appendix A notation standard & N9 tensor-axis wide table); `p.150` (worked probability-vector solution); `p.270` closing Four-Milestone Delivery Ladder | Passed | Unverified |

No line collisions, global scaling anomalies (`min_CTM=0.7500` across all six volumes), broken SVGs, clipped tables, or corrupted CJK/Kangxi radical glyphs (`U+2E80–U+2FDF`) were observed in the sampled pages. For failures, record the page, visible or spoken symptom, reproduction steps, and retest. In a disposable copy, remove one figure description or swap two formula descriptions to confirm that the difference is detectable even when appearance is unchanged. File comparisons alone cannot certify screen-reader usability.
