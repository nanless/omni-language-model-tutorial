# Reading checks for the bound editions

Compare the previous and rebuilt copies of one language at a time with `.venv/bin/python scripts/compare_pdf_editions.py original.pdf rebuilt.pdf`. Record file hashes and the first differing object, page, or structure path. Byte equality and agreement on the selected content checks are separate results. Keep all tags and thresholds intact during diagnosis.

Save a fresh record for each release. Record the commit, build date, operating system, browser, fonts, PDF viewer, and screen reader versions. Find the same content after repagination. Page numbers below count the cover as page 1 and serve only as starting points. Check at 100% and again at 200% zoom. Use Pass, Fail, or Unverified. Leave unperformed checks unverified.

| Sample | Action and expected result | Chinese | English |
|---|---|---|---|
| Dense text, originally p. 710 in Chinese and p. 1002 in English | Read the whole page. Inspect subscripts, superscripts, punctuation, and column edges for clipping, missing glyphs, and collisions. | Unverified | Unverified |
| Chapter 14 evaluation tables | Read across a page boundary. Check header associations, spoken formulas in repeated headers, and the first body row. | Unverified | Unverified |
| Formulas with text annotations and adjacent paragraphs | Compare signs, indices, numerators, and denominators. Advance in reading order with a screen reader and record how the English descriptions sound in context. | Unverified | Unverified |
| Chapter 9 exercises, nested lists, and figures | Check question, hints, and answers in order. Verify figure descriptions, expanded disclosures, and section destinations. | Unverified | Unverified |
| Sparse pages, originally 17, 46, 309 in Chinese and 105, 1057 in English | Check adjoining pages for continuity, missing content, and orphaned closing markers. | Unverified | Unverified |

For failures, record the page, visible or spoken symptom, reproduction steps, and retest. In a disposable copy, remove one figure description or swap two formula descriptions. Confirm that the difference is detectable even when appearance is unchanged. File comparisons alone cannot certify screen-reader usability.
