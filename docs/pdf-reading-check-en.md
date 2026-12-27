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

- **Chinese three-volume total**: **901 pages** · `42.31 MiB` · `735` bookmarks · `8,005` `/Formula` nodes · `min_CTM=0.7500` across all volumes
- **English three-volume total**: **936 pages** · `36.78 MiB` · `735` bookmarks · `8,170` `/Formula` nodes · `min_CTM=0.7500` across all volumes

| Language & Volume | Output Path | Pages | Size | Bookmarks | `/Formula` | `min_CTM` | `/SourceDigest` | SHA-256 (verified baseline) |
|---|---|---:|---:|---:|---:|---:|---|---|
| Chinese Vol. I (byte-identical to `dist/omni-lm-tutorial.pdf`) | [`dist/omni-lm-tutorial-vol1.pdf`](../dist/omni-lm-tutorial-vol1.pdf) | **406** | `24.65 MiB` | `427` | `3,517` | `0.7500` | `835da572d623` | `f44d26889f8cac09e66b9a2fe54adf04945a68e60c2c215e4ba47afdace10a20` |
| Chinese Vol. II (Frontiers & Handbooks) | [`dist/omni-lm-tutorial-vol2.pdf`](../dist/omni-lm-tutorial-vol2.pdf) | **219** | `9.06 MiB` | `232` | `973` | `0.7500` | `bb04bd3eb6a2` | `ce428afbb9050d1f669da06bf9ae8ec03f994d00f61161641c772b580e4d7513` |
| Chinese Vol. III (Workbook & Reference) | [`dist/omni-lm-tutorial-vol3.pdf`](../dist/omni-lm-tutorial-vol3.pdf) | **276** | `8.60 MiB` | `76` | `3,515` | `0.7500` | `1348cacf8b23` | `68726155907db4c9ec6b435cf1a2ec329a058fe1d55cb684958f40e21421cb30` |
| English Vol. I (byte-identical to `dist/omni-lm-tutorial-en.pdf`) | [`dist/omni-lm-tutorial-en-vol1.pdf`](../dist/omni-lm-tutorial-en-vol1.pdf) | **438** | `21.75 MiB` | `427` | `3,733` | `0.7500` | `6e2032f16a11` | `7ad0a4ac26bfba9f8122c80933b3ded11fdf4f201a05728662d5c898a394464b` |
| English Vol. II (Frontiers & Handbooks) | [`dist/omni-lm-tutorial-en-vol2.pdf`](../dist/omni-lm-tutorial-en-vol2.pdf) | **226** | `7.57 MiB` | `232` | `939` | `0.7500` | `49b8ed8e0b55` | `fa37ce25da35bb9269b6fc6332627e26c3c6bd0d4c83572d17b285557117e3c0` |
| English Vol. III (Workbook & Reference) | [`dist/omni-lm-tutorial-en-vol3.pdf`](../dist/omni-lm-tutorial-en-vol3.pdf) | **270** | `7.47 MiB` | `76` | `3,498` | `0.7500` | `7deefc742ff6` | `47d5e4b9ac618b9d046239ff07bc2205c1461d2c82c4668dcb6db4524e2886a0` |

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
| English Vol. III `p.1` / `p.2` / `p.3` / `p.5–6` / `p.150` / `p.272` | Cover, `p.2` Appendices TOC, and `p.3` 23-workbook TOC; `p.5–6` (Appendix A notation standard & N9 tensor-axis wide table); `p.150` (worked probability-vector solution); `p.272` closing Four-Milestone Delivery Ladder | Passed | Unverified |

No line collisions, global scaling anomalies (`min_CTM=0.7500` across all six volumes), broken SVGs, clipped tables, or corrupted CJK/Kangxi radical glyphs (`U+2E80–U+2FDF`) were observed in the sampled pages. For failures, record the page, visible or spoken symptom, reproduction steps, and retest. In a disposable copy, remove one figure description or swap two formula descriptions to confirm that the difference is detectable even when appearance is unchanged. File comparisons alone cannot certify screen-reader usability.
