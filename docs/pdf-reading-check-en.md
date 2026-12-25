# Reading checks for the bound editions

[简体中文](pdf-reading-check.md)

## Comparing two builds

Keep both final PDFs of one language as `original.pdf` and `rebuilt.pdf`. For a reproducibility test, use separate clean directories with the same sources, build date, dependencies, browser and fonts. Archive both PDFs with the JSON output below. A size difference, the original checksum and screenshots alone cannot recover the first differing object.

```bash
.venv/bin/python scripts/compare_pdf_editions.py original.pdf rebuilt.pdf > comparison.json
.venv/bin/python -m unittest tests.test_pdf_comparison
```

Read `byte_equal` first. Identical files skip duplicate parsing. For other pairs, `first_byte_difference` gives the zero-based offset. The cross-reference tables identify the corresponding physical objects in `physical_details`. When both are object streams, `packed_member_difference` can also locate the first differing member after decompression. Object numbers identify storage locations within a file.

Then inspect `checked_semantics_equal` and `semantic_difference`. For example, `page/2/annotation/0` means the first annotation on page 2 and `tags/K/0` means the first child of the structure root. The comparison covers bookmark and link targets, structure and reverse associations, spoken text, page geometry, paint streams, embedded font programs and mappings, images and nested graphics. It reports the first differing record. Matching records give exit code 0 by default. Add `--require-byte-equal` to reject changes in storage as well.

This diagnostic targets the book's generated PDFs. Matching records cannot establish agreement on all metadata, visual appearance or screen-reader behavior. Run both publication checks before release.

## Current bound baseline and historical visual sample

Both volumes were built on `2026-12-25`. The source digest identifies the inputs. Use the file SHA-256 to check downloaded bytes.

- **Chinese edition** [`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf) · **1,030 pages** · `575` bookmarks · `43.84 MiB` · `/SourceDigest: f15db4583b22` · SHA-256 `454a174be36af6410dca9485efa790f873304167a0d0c8270c5d02ab20113004`
- **English edition** [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf) · **1,101 pages** · `575` bookmarks · `40.30 MiB` · `/SourceDigest: 5041156c9fa3` · SHA-256 `73f9dcdeb17ddfb7429354f2d27679435cce34e0fb2bb8728f3b24e42d8b482e`

The `2026-12-15` historical edition sampled both covers, Figure 16 on Chinese page 177, and Figure 52 on English page 736. The table below records earlier visual samples from `8ef26cc`. Its page numbers apply only to that revision.

| Sample | Chinese | English |
|---|---|---|
| Dense pages | Page 714 separates the numerator, denominator and subscripts in Eq. 13-7. The small labels for 100 and 32 SMs in Figure 125 are legible at higher resolution. | Page 1008 lists references 17–30 with the last continuing onto the next page. |
| Chapter 14 tables | Pages 779–780 repeat the five-column header. The second page starts with Gemini. | Pages 799–800 repeat the five-column header. The first Qwen3-TTS row on the second page keeps latency in the last column. |
| Chapter 9 exercise | Page 520 separates the three tasks in E09-08, the hint and the key steps. | Page 530 shows all three tasks and two hints with legible ceiling notation and cumulative offsets. |

No overlapping lines or clipping were observed in these samples. Two raster resolutions cannot establish viewer zoom behavior. Screen-reader use, accessible reflow and paper output remain unverified.

## Template for each release

Record the commit, build date, file hashes, page counts, sizes, operating system, browser, fonts and screen reader versions. The page numbers below refer to the `2026-12-25` edition, counting each cover as page 1. Inspect at 100% and 200%. Keep unperformed checks marked unverified.

| Sample | Action and expected result | Chinese | English |
|---|---|---|---|
| Figure 125 and adjacent text, Chinese p. `654` and English p. `702` | Read the whole page. Inspect Figure 125 labels, subscripts, superscripts, punctuation, and column edges for clipping, missing glyphs, and collisions. | Unverified | Unverified |
| Chapter 15, matrices 3 and 5, Chinese pp. `704–705` and English pp. `757–758` | Inspect both single-page 5-row pillar summary tables for header-to-cell associations, numeric alignment, and inline math legibility; confirm zero column clipping and accurate row-by-row screen-reader output. | Unverified | Unverified |
| Section 14.2.3 and equations, Chinese p. `655` and English pp. `703–704` | Compare signs, indices, numerators, and denominators. Advance in reading order with a screen reader and record how the English descriptions sound in context. | Unverified | Unverified |
| Exercise `E09-08`, starting on Chinese p. `478` and English p. `509` | Check question, hints, and answers in order. Verify figure descriptions, expanded disclosures, and section destinations. | Unverified | Unverified |
| Contents and last page, Chinese pp. `2–15` & p. `1,030`; English pp. `2–16` & p. `1,101` | Verify clickable right-aligned TOC page numbers and dotted leaders from p. 2 onward (100% matching bookmark destinations), zero narrow-column short-reference orphan wraps (`Ch. N`, `Gate 2b`, `App. C`), and clean closing continuity. | Unverified | Unverified |

For failures, record the page, visible or spoken symptom, reproduction steps, and retest. In a disposable copy, remove one figure description or swap two formula descriptions. Confirm that the difference is detectable even when appearance is unchanged. File comparisons alone cannot certify screen-reader usability.
