# Reading Checks for the Nine-Volume PDF/UA-1 Editions (v3.0.0)

[简体中文](pdf-reading-check.md)

## Downloading and Verifying the 18 Release PDF/UA-1 Volumes

Starting with `v3.0.0`, the monograph is published as **nine paired hardcover volumes (`Vol.0`–`Vol.8`, 9 Chinese + 9 English = 18 official PDF/UA-1 volumes)**. Rather than committing large binary PDFs into Git history, all 18 files are distributed via immutable GitHub Releases `v3.0.0` assets and anchored by [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json) (recording exact page counts, byte sizes, `/SourceDigest`, HTML input SHA-256, and final PDF SHA-256).

Run these commands from the repository root to check the manifest offline, verify the remote release assets, or fetch individual volumes on demand:

```bash
# Guard N-06: verify dist/PDF_MANIFEST.json schema and 18-volume metadata offline
.venv/bin/python scripts/download_pdfs.py --check-manifest

# Remote release check: verify all 18 immutable v3.0.0 GitHub Releases URLs and byte lengths
.venv/bin/python scripts/download_pdfs.py --verify-remote --lang both

# On-demand verified download with SHA-256 check (--lang: zh|en|both; --volume: vol0..vol8)
.venv/bin/python scripts/download_pdfs.py --lang en --volume vol0
```

## Comparing Two Builds

Keep both final PDFs of one language and volume as `original.pdf` and `rebuilt.pdf`. For a reproducibility test, use separate clean directories with the same sources, build date, dependencies, browser, and fonts. Archive both PDFs with the JSON output below. A size difference, the original checksum, and screenshots alone cannot recover the first differing object.

```bash
.venv/bin/python scripts/compare_pdf_editions.py original.pdf rebuilt.pdf > comparison.json
.venv/bin/python -m unittest tests.test_pdf_comparison
```

Read `byte_equal` first. Identical files skip duplicate parsing. For other pairs, `first_byte_difference` gives the zero-based offset. The cross-reference tables identify the corresponding physical objects in `physical_details`. When both are object streams, `packed_member_difference` can also locate the first differing member after decompression. Object numbers identify storage locations within a file.

Then inspect `checked_semantics_equal` and `semantic_difference`. For example, `page/2/annotation/0` means the first annotation on page 2 and `tags/K/0` means the first child of the structure root. The comparison covers bookmark and link targets, structure and reverse associations, spoken text, page geometry, paint streams, embedded font programs and mappings, images, and nested graphics. It reports the first differing record. Matching records give exit code 0 by default. Add `--require-byte-equal` to reject changes in storage as well.

This diagnostic targets the book's generated PDFs. Matching records cannot establish agreement on all metadata, visual appearance, or screen-reader behavior. Run both publication checks (`scripts/quality_check.py --pdf-mode release-manifest` and `scripts/quality_check_en.py --pdf-mode release-manifest`) before release.

## Current v3.0.0 Nine-Volume PDF/UA-1 Baseline (18 Volumes)

All 18 PDF/UA-1 volumes share the `2026-12-25` edition cutoff and build date and are built in parallel by `scripts/build_pdf.py` (Chinese) and `scripts/build_pdf_en.py` (English). Every volume passes PDF/UA-1 tagging, `min_CTM >= 0.7500`, zero Kangxi radical corruption (`U+2E80–U+2FDF`), and zero orphan wrap rules. Full 64-character SHA-256 digests and input fingerprints live in [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json):

- **Chinese 9-volume total**: **`1,839` pages** · **`96.72 MiB`** (`101,416,365 B`)
- **English 9-volume total**: **`1,990` pages** · **`81.31 MiB`** (`85,261,965 B`)
- **Bilingual 18-volume total**: **`3,829` pages** · **`178.03 MiB`** (`186,678,330 B`)

| Volume ID | Language & Scope | Pages | Size (`MiB` / Bytes) | `source_digest` | `sha256` (first 12) | Immutable `v3.0.0` Release Asset |
|---|---|---:|---:|---|---|---|
| `zh-vol0` | Chinese Vol.0 (Getting Started Ramp) | **46** | `3.86 MiB` (`4,048,130 B`) | `003ea9d868e5` | `608e9d0dbbf9` | [`omni-lm-tutorial-vol0.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol0.pdf) |
| `en-vol0` | English Vol.0 (Getting Started Ramp) | **48** | `2.98 MiB` (`3,127,069 B`) | `51cb7e90bfa1` | `64d477b8c9d8` | [`omni-lm-tutorial-en-vol0.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol0.pdf) |
| `zh-vol1` | Chinese Vol.1 (Perception, Front-Ends, SSL & ASR) | **262** | `13.27 MiB` (`13,918,701 B`) | `b80d1abf54af` | `329743e981e7` | [`omni-lm-tutorial-vol1.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol1.pdf) |
| `en-vol1` | English Vol.1 (Perception, Front-Ends, SSL & ASR) | **269** | `11.26 MiB` (`11,811,758 B`) | `81f641e32653` | `e08e3efa505e` | [`omni-lm-tutorial-en-vol1.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol1.pdf) |
| `zh-vol2` | Chinese Vol.2 (Audio Understanding, Backbones & Interpretability) | **211** | `12.28 MiB` (`12,877,119 B`) | `aec75e0d2b8f` | `f1d1684c5fac` | [`omni-lm-tutorial-vol2.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol2.pdf) |
| `en-vol2` | English Vol.2 (Audio Understanding, Backbones & Interpretability) | **223** | `10.39 MiB` (`10,896,543 B`) | `145df98473e5` | `4888e06fe236` | [`omni-lm-tutorial-en-vol2.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol2.pdf) |
| `zh-vol3` | Chinese Vol.3 (Speech Output, Full-Duplex, Voice Agents & Serving) | **197** | `13.60 MiB` (`14,264,689 B`) | `750603d6734d` | `ce1b2d5e2857` | [`omni-lm-tutorial-vol3.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol3.pdf) |
| `en-vol3` | English Vol.3 (Speech Output, Full-Duplex, Voice Agents & Serving) | **214** | `11.57 MiB` (`12,128,450 B`) | `41864315e1db` | `98f4425d4dfa` | [`omni-lm-tutorial-en-vol3.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol3.pdf) |
| `zh-vol4` | Chinese Vol.4 (Pretraining, SFT, Online RL & Audio Safety) | **172** | `10.22 MiB` (`10,716,163 B`) | `ccdd3e79cbea` | `173af34a3df3` | [`omni-lm-tutorial-vol4.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol4.pdf) |
| `en-vol4` | English Vol.4 (Pretraining, SFT, Online RL & Audio Safety) | **184** | `8.29 MiB` (`8,690,361 B`) | `0b0544996b56` | `7d525db476b4` | [`omni-lm-tutorial-en-vol4.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol4.pdf) |
| `zh-vol5` | Chinese Vol.5 (Corpora, Benchmarks & Hard-Case Analysis) | **194** | `11.56 MiB` (`12,123,931 B`) | `b2b855f98010` | `4395c38980de` | [`omni-lm-tutorial-vol5.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol5.pdf) |
| `en-vol5` | English Vol.5 (Corpora, Benchmarks & Hard-Case Analysis) | **208** | `9.54 MiB` (`10,000,058 B`) | `92d38b642ebc` | `60972908a35b` | [`omni-lm-tutorial-en-vol5.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol5.pdf) |
| `zh-vol6` | Chinese Vol.6 (Electives: Acoustic Gen, Music & Spatial Audio) | **101** | `9.21 MiB` (`9,659,211 B`) | `018df983316f` | `744db55847e2` | [`omni-lm-tutorial-vol6.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol6.pdf) |
| `en-vol6` | English Vol.6 (Electives: Acoustic Gen, Music & Spatial Audio) | **114** | `7.60 MiB` (`7,974,146 B`) | `cc54815ff262` | `5a64519db6fa` | [`omni-lm-tutorial-en-vol6.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol6.pdf) |
| `zh-vol7` | Chinese Vol.7 (38 Workbooks, 16 Capstones & Appendices A–C) | **474** | `14.93 MiB` (`15,656,510 B`) | `b14fe4684287` | `fdc70e16b2a7` | [`omni-lm-tutorial-vol7.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol7.pdf) |
| `en-vol7` | English Vol.7 (38 Workbooks, 16 Capstones & Appendices A–C) | **537** | `14.09 MiB` (`14,777,876 B`) | `772ab33ac0c1` | `823efca53c3e` | [`omni-lm-tutorial-en-vol7.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol7.pdf) |
| `zh-vol8` | Chinese Vol.8 (Source Handbooks `HB-00`–`HB-07` & 5 Workshops) | **182** | `7.77 MiB` (`8,151,911 B`) | `5f39da238e6c` | `8978dcb81edd` | [`omni-lm-tutorial-vol8.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol8.pdf) |
| `en-vol8` | English Vol.8 (Source Handbooks `HB-00`–`HB-07` & 5 Workshops) | **193** | `5.58 MiB` (`5,855,704 B`) | `9e5e8d6bef4c` | `a4c0d4841363` | [`omni-lm-tutorial-en-vol8.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol8.pdf) |

## v3.0.0 Physical Page Inspection Log (Wave 10 R2 · 150 DPI)

The physical page numbers below refer to the current `v3.0.0` nine-volume release (build date `2026-12-25`, counting each volume cover as page `1`). Ten representative physical pages across covers, dense derivations, wide tables, bilingual SVG/PNG figures, and thick-volume tail sections were rendered to **150 DPI PNG** and inspected by eye. Raster inspection verifies static layout only; live screen-reader playback, accessible reflow, and physical printing remain marked unverified until performed.

| Volume & Sampled Physical Page | Checked Layout Elements | 150 DPI Visual Check | Screen Reader / Print |
|---|---|---|---|
| `zh-vol2` `p.78` | Chinese Vol.2 dense derivations, math & tables | Zero clipping, overlap, or garbled glyphs (Passed) | Unverified |
| `zh-vol2` `p.88` | Chinese Vol.2 figures, captions & margin bounds | Zero clipping, overlap, or garbled glyphs (Passed) | Unverified |
| `zh-vol3` `p.24` | Chinese Vol.3 codec & streaming diagram layout | Zero clipping, overlap, or garbled glyphs (Passed) | Unverified |
| `zh-vol3` `p.69` | Chinese Vol.3 full-duplex timing tables & equation tags | Zero clipping, overlap, or garbled glyphs (Passed) | Unverified |
| `zh-vol6` `p.12` | Chinese Vol.6 elective equations & acoustic generation figures | Zero clipping, overlap, or garbled glyphs (Passed) | Unverified |
| `zh-vol8` `p.4` | Chinese Vol.8 TOC depth control & handbook opening | Zero clipping, overlap, or garbled glyphs (Passed) | Unverified |
| `zh-vol8` `p.145` | Chinese Vol.8 source listings & wrapped `<pre>` blocks | Zero clipping, overlap, or garbled glyphs (Passed) | Unverified |
| `en-vol1` `p.1` | English Vol.1 cover typography & layout | Zero clipping, overlap, or garbled glyphs (Passed) | Unverified |
| `en-vol1` `p.164` | English Vol.1 mid-volume formulas & mixed figure flow | Zero clipping, overlap, or garbled glyphs (Passed) | Unverified |
| `zh-vol7` `p.444` | Chinese Vol.7 thick-volume appendix & solution tail | Zero clipping, overlap, or garbled glyphs (Passed) | Unverified |

All ten sampled pages were rendered to 150 DPI PNG and passed visual inspection with zero clipping, overlapping text, broken SVGs, orphan wraps, or corrupted CJK/Kangxi radical glyphs (`U+2E80–U+2FDF`). Global `min_CTM`, PDF/UA-1 structure completeness, and internal bookmark/link checks across all 18 volumes come from the automated build gates and `quality_check{,_en}.py --pdf-mode release-manifest`, not from these ten pages alone.

> **Historical archive (v2.0 three-volume baseline)**: The earlier Edition 2.0 six-page visual check (`zh-vol1` p.21/p.22/p.219, `en-vol1` p.238/p.321, `en-vol2` p.20 across Chinese `1,002` pages / `48.61 MiB` and English `1,056` pages / `41.23 MiB`, all passed) is retained as historical record; legacy local `dist/omni-lm-tutorial*.pdf` binaries are no longer tracked in Git.

## Overwide `<pre>` Blocks and the Wrap Audit

When a `<pre>` block (code, aligned ASCII diagrams, rule lines) is wider than the A4 text column, the build first shrinks its font size automatically down to a floor of `9 px`. Lines that still do not fit at the floor wrap with `pre-wrap`. A wrap can split a rule line in two, so `scripts/pdf_wrap_audit.py` scans compiled PDFs read-only for a stray fragment made only of rule characters directly under a full-width rule and lists each suspicious page. The script detects only this specific break and does not cover other layout issues.

```bash
.venv/bin/python scripts/pdf_wrap_audit.py
```

## Known Scope Boundaries

- **Static raster checks vs. live screen-reader review**: Semantic file comparison and 150 DPI raster inspection cannot replace live screen-reader playback, accessible reflow testing, or physical print inspection. Log volume ID, physical page, visible or spoken symptom, reproduction inputs, and retest outcomes for any failure.
- **Right-edge inline math proximity**: A small number of lines containing long inline equations sit visually close to the right margin; future audits should measure exact PDF text bounding boxes rather than claiming zero right-edge overflow across uninspected pages.
