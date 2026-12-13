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

## Visual sampling example

For commit `8ef26cc`, Poppler 26.11.0 rendered whole pages at 96 dpi and selected details at 192 dpi. The following page numbers apply to that revision.

| Sample | Chinese | English |
|---|---|---|
| Dense pages | Page 714 separates the numerator, denominator and subscripts in Eq. 13-7. The small labels for 100 and 32 SMs in Figure 125 are legible at higher resolution. | Page 1008 lists references 17–30 with the last continuing onto the next page. |
| Chapter 14 tables | Pages 779–780 repeat the five-column header. The second page starts with Gemini. | Pages 799–800 repeat the five-column header. The first Qwen3-TTS row on the second page keeps latency in the last column. |
| Chapter 9 exercise | Page 520 separates the three tasks in E09-08, the hint and the key steps. | Page 530 shows all three tasks and two hints with legible ceiling notation and cumulative offsets. |

No overlapping lines or clipping were observed in these samples. Two raster resolutions cannot establish viewer zoom behavior. Screen-reader use, accessible reflow and paper output remain unverified.

## Template for each release

Save a fresh record for each release. Record the commit, build date, operating system, browser, fonts, PDF viewer, and screen reader versions. Find the same content after repagination. Page numbers below count the cover as page 1 and serve only as starting points. Check at 100% and again at 200% zoom. Use Pass, Fail, or Unverified. Leave unperformed checks unverified.

| Sample | Action and expected result | Chinese | English |
|---|---|---|---|
| Dense text, originally p. 710 in Chinese and p. 1002 in English | Read the whole page. Inspect subscripts, superscripts, punctuation, and column edges for clipping, missing glyphs, and collisions. | Unverified | Unverified |
| Chapter 14 evaluation tables | Read across a page boundary. Check header associations, spoken formulas in repeated headers, and the first body row. | Unverified | Unverified |
| Formulas with text annotations and adjacent paragraphs | Compare signs, indices, numerators, and denominators. Advance in reading order with a screen reader and record how the English descriptions sound in context. | Unverified | Unverified |
| Chapter 9 exercises, nested lists, and figures | Check question, hints, and answers in order. Verify figure descriptions, expanded disclosures, and section destinations. | Unverified | Unverified |
| Sparse pages, originally 17, 46, 309 in Chinese and 105, 1057 in English | Check adjoining pages for continuity, missing content, and orphaned closing markers. | Unverified | Unverified |

For failures, record the page, visible or spoken symptom, reproduction steps, and retest. In a disposable copy, remove one figure description or swap two formula descriptions. Confirm that the difference is detectable even when appearance is unchanged. File comparisons alone cannot certify screen-reader usability.
