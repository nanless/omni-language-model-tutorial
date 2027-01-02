"""Adversarial and positive unit tests for Phase 2 Batch 1 infrastructure (locked 6-dep stdlib-only)."""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import ast
import shutil
from scripts import (
    build_pdf,
    build_pdf_en,
    build_site,
    build_site_en,
    shared_content_render,
    legacy_redirects as lr,
    manifest_utils as mu,
    portable_figure_report_checks as pfrc,
    quality_check,
    relocate_evidence_lines as reloc,
    review_evidence,
)

ROOT = Path(__file__).resolve().parents[1]
_MANIFEST_BOOT = mu.load_manifest(ROOT)
IS_V3_ACTIVE = bool(mu.is_v3_active(_MANIFEST_BOOT))
IS_V4_ACTIVE = bool(mu.is_v4_active(_MANIFEST_BOOT))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TestLegacyRedirectsInfrastructure(unittest.TestCase):
    @unittest.skipIf(
        IS_V3_ACTIVE or IS_V4_ACTIVE,
        "v2.x Option C 28-redirect blueprint superseded by v3.0/v4.0 flat 1-hop table",
    )
    def test_active_and_staged_option_c_closure_match_blueprint(self) -> None:
        spec = lr.load_redirect_spec()
        self.assertEqual(len(spec["active_redirects"]), 28)
        self.assertEqual(
            spec["in_page_fragment_redirects"]["00_math-foundations.html"]["sec-0-2-6"],
            ("13_audio-reinforcement-learning.html", "sec-13-1"),
        )

        staged = spec["staged_option_c_flattened"]
        self.assertIsNotNone(staged)
        assert staged is not None
        self.assertEqual(len(staged), 28)

        blueprint = json.loads(
            (ROOT / "reports/carbon_phase2_chapter_mapping_2026-12-21.json").read_text(encoding="utf-8")
        )
        bp_map = blueprint["flattened_legacy_html_redirects_option_c"]
        expected = {
            k: v.split(" ")[0]
            for k, v in bp_map.items()
            if "RESTORED CANONICAL" not in v
        }
        actual = {k: v["default"] for k, v in staged.items()}
        self.assertEqual(actual, expected)

        # Restored canonicals MUST NOT appear as redirect stubs in Option C
        for restored in (
            "09_full-duplex-dialogue.html",
            "10_voice-agent-engineering.html",
            "16_safety-watermarking-privacy.html",
        ):
            self.assertNotIn(restored, staged)

        # Zero 2-hop chains: no destination may be another redirect key
        for old_html, entry in staged.items():
            self.assertNotIn(entry["default"], staged, old_html)
            for t_html, _ in entry["parsed_fragments"].values():
                self.assertNotIn(t_html, staged, old_html)

        # Cross-file split & transitive closure verification (v2 flattens exercises directly to exXX_*.html)
        ch10_split = staged["10_sft-preference-and-audio-rl.html"]
        self.assertEqual(ch10_split["default"], "12_multimodal-sft-and-preference.html")
        self.assertEqual(ch10_split["fragments"]["sec-10-1-2"], "sec-12-1-2")
        self.assertEqual(ch10_split["fragments"]["sec-10-6-2"], "sec-12-4-2")
        self.assertEqual(
            ch10_split["fragments"]["e10-10"],
            "ex12_multimodal-sft-and-preference.html#e12-10",
        )
        self.assertEqual(
            ch10_split["fragments"]["sec-10-4-1"],
            "13_audio-reinforcement-learning.html#sec-13-2-1",
        )
        self.assertEqual(
            ch10_split["fragments"]["e10-15"],
            "ex13_audio-reinforcement-learning.html#e13-05",
        )

        # 2-generation transitive split: pre-b8e6827 11_sft -> v4 10_sft -> Option C 12_sft / 13_rl
        ch11_old = staged["11_sft-preference-and-audio-rl.html"]
        self.assertEqual(ch11_old["default"], "12_multimodal-sft-and-preference.html")
        self.assertEqual(ch11_old["fragments"]["sec-11-1"], "sec-12-1")
        self.assertEqual(
            ch11_old["fragments"]["sec-11-4"],
            "13_audio-reinforcement-learning.html#sec-13-2",
        )
        self.assertEqual(
            ch11_old["fragments"]["sec-11-5"],
            "13_audio-reinforcement-learning.html#sec-13-3",
        )

        # Staged in-page relocated section: Ch00 §0.2.6 -> Ch13 §13.1
        in_page = spec["staged_option_c_in_page"]
        assert in_page is not None
        self.assertEqual(
            in_page["00_math-foundations.html"]["sec-0-2-6"],
            ("13_audio-reinforcement-learning.html", "sec-13-1"),
        )

    @unittest.skipUnless(IS_V3_ACTIVE, "v3.0 73-redirect flat 1-hop closure check")
    def test_v3_active_redirects_flat_1hop_and_in_page_closure(self) -> None:
        spec = lr.load_redirect_spec()
        manifest = mu.load_manifest(ROOT)
        self.assertEqual(spec["raw"].get("active_epoch"), "v3_0_nine_volumes")
        active = spec["active_redirects"]
        self.assertEqual(len(active), 73)

        canonical_htmls = (
            {ch["html"] for ch in mu.authored_chapters(manifest)}
            | {ex["html"] for ex in mu.authored_exercise_docs(manifest)}
            | set(mu.STANDALONE_SITE_PAGES)
            | {"capstones.html"}
        )

        # Zero 2-hop chains and every redirect target resolves to a canonical v3 HTML page
        for old_html, entry in active.items():
            self.assertNotIn(old_html, canonical_htmls, f"Redirect collides with canonical {old_html}")
            self.assertNotIn(entry["default"], active, f"2-hop default redirect on {old_html}")
            self.assertIn(entry["default"], canonical_htmls, f"Non-canonical default target for {old_html}")
            for t_html, _anchor in entry["parsed_fragments"].values():
                self.assertNotIn(t_html, active, f"2-hop fragment redirect on {old_html}")
                self.assertIn(t_html, canonical_htmls, f"Non-canonical fragment target {t_html} on {old_html}")

        # Representative v2 -> v3 chapter, exercise, and capstone fragment mappings
        ch00_entry = active["00_math-foundations.html"]
        self.assertEqual(ch00_entry["default"], "00b_sound-io-and-spectrograms.html")
        self.assertEqual(
            ch00_entry["fragments"]["e00-01"],
            "ex02_audio-io-physics-classical-features.html#e02-01",
        )
        ch04_entry = active["04_asr-translation-speaker.html"]
        self.assertEqual(ch04_entry["default"], "06_streaming-asr-core-algorithms.html")
        self.assertEqual(ch04_entry["fragments"]["cap-04"], "capstones.html#cap-03")

        # In-page fragment redirects cover overview legacy capstones and Ch01 exercises
        in_page = spec["in_page_fragment_redirects"]
        self.assertEqual(in_page["00_overview.html"]["legacy-cap-04"], ("capstones.html", "cap-03"))
        self.assertEqual(
            in_page["01_problem-definition.html"]["e01-01"],
            ("ex01_problem-definition.html", "e01-01"),
        )

    @unittest.skipUnless(IS_V4_ACTIVE, "v4.0 114-redirect flat 1-hop closure check")
    def test_v4_active_redirects_flat_1hop_and_in_page_closure(self) -> None:
        spec = lr.load_redirect_spec()
        manifest = mu.load_manifest(ROOT)
        self.assertEqual(spec["raw"].get("active_epoch"), "v4_0_twelve_volumes")
        active = spec["active_redirects"]
        self.assertEqual(len(active), 114)

        canonical_htmls = (
            {ch["html"] for ch in mu.authored_chapters(manifest)}
            | {ex["html"] for ex in mu.authored_exercise_docs(manifest)}
            | set(mu.STANDALONE_SITE_PAGES)
            | {"capstones.html"}
        )

        # Zero cycles, zero 2-hop chains, zero canonical collisions, and every target resolves to a canonical v4 page
        for old_html, entry in active.items():
            self.assertNotIn(old_html, canonical_htmls, f"Redirect collides with canonical {old_html}")
            self.assertNotEqual(entry["default"], old_html, f"Self-loop on {old_html}")
            self.assertNotIn(entry["default"], active, f"2-hop default redirect on {old_html}")
            self.assertIn(entry["default"], canonical_htmls, f"Non-canonical default target for {old_html}")
            for t_html, _anchor in entry["parsed_fragments"].values():
                self.assertNotIn(t_html, active, f"2-hop fragment redirect on {old_html}")
                self.assertIn(t_html, canonical_htmls, f"Non-canonical fragment target {t_html} on {old_html}")

        # Representative v1/v2/v3 -> v4 chapter, exercise, and capstone fragment mappings
        ch00_entry = active["00_math-foundations.html"]
        self.assertEqual(ch00_entry["default"], "00a_acoustics-intuition.html")
        self.assertEqual(
            ch00_entry["fragments"]["e00-01"],
            "ex02_audio-io-physics-classical-features.html#e02-01",
        )
        self.assertEqual(
            active["00b_sound-io-and-spectrograms.html"]["default"],
            "00a_acoustics-intuition.html",
        )
        ch04_entry = active["04_asr-translation-speaker.html"]
        self.assertEqual(ch04_entry["default"], "10_streaming-asr-core-algorithms.html")
        self.assertEqual(ch04_entry["fragments"]["cap-04"], "capstones.html#cap-03")

        # In-page fragment redirects cover overview legacy capstones and Ch01 exercises
        in_page = spec["in_page_fragment_redirects"]
        self.assertEqual(in_page["00_overview.html"]["legacy-cap-04"], ("capstones.html", "cap-03"))
        self.assertEqual(
            in_page["01_problem-definition.html"]["e01-01"],
            ("ex01_problem-definition.html", "e01-01"),
        )

    def test_rejects_cycles_self_loops_2hop_active_canonical_collisions_and_xss(self) -> None:
        canon = {"01_a.html", "02_b.html", "03_c.html"}

        # 1. Self-loop
        with self.assertRaisesRegex(ValueError, "Self-loop"):
            lr.flatten_redirect_map({"09_old.html": "09_old.html"}, canonical_htmls=canon)

        # 2. 2-cycle & 3-cycle
        with self.assertRaisesRegex(ValueError, "Redirect cycle detected"):
            lr.flatten_redirect_map(
                {"08_x.html": "09_y.html", "09_y.html": "08_x.html"},
                canonical_htmls=canon,
            )

        # 3. Fragment cycle across files
        with self.assertRaisesRegex(ValueError, "Unmapped|cycle|non-canonical"):
            lr.flatten_redirect_map(
                {
                    "08_x.html": {"default": "09_y.html", "fragments": {"sec-8-1": "09_y.html#sec-9-1"}},
                    "09_y.html": {"default": "01_a.html", "fragments": {"sec-9-1": "08_x.html#sec-8-1"}},
                },
                canonical_htmls=canon,
            )

        # 4. Unflattened 2-hop chain in active table must fail when require_already_flat=True
        raw_2hop = {
            "07_u.html": {"default": "08_v.html", "fragments": {"sec-7-1": "sec-8-1"}},
            "08_v.html": {"default": "01_a.html", "fragments": {"sec-8-1": "sec-1-1"}},
        }
        with self.assertRaisesRegex(ValueError, "Unflattened multi-hop"):
            lr.flatten_redirect_map(raw_2hop, canonical_htmls=canon, require_already_flat=True)
        flat = lr.flatten_redirect_map(raw_2hop, canonical_htmls=canon, require_already_flat=False)
        self.assertEqual(flat["07_u.html"]["default"], "01_a.html")
        self.assertEqual(flat["07_u.html"]["fragments"]["sec-7-1"], "sec-1-1")

        # 5. Canonical collision without eviction fails closed
        with self.assertRaisesRegex(ValueError, "collides with canonical"):
            lr.flatten_redirect_map({"01_a.html": "02_b.html"}, canonical_htmls=canon)

        # 6. Missing / non-canonical target fails closed
        with self.assertRaisesRegex(ValueError, "non-canonical missing target"):
            lr.flatten_redirect_map({"09_old.html": "99_missing.html"}, canonical_htmls=canon)

        # 7. Unsafe filenames, traversal, URL schemes, and XSS payloads fail closed
        bad_filenames = [
            "../01_a.html",
            "sub/01_a.html",
            "javascript:alert(1).html",
            "https://evil.example/01_a.html",
            "//evil.example/01_a.html",
            "01_a.html?x=1",
            '01_a".html',
            "01_a.md",
        ]
        for bad in bad_filenames:
            with self.subTest(bad_filename=bad):
                with self.assertRaises(ValueError):
                    lr.validate_safe_html_filename(bad)

        bad_anchors = [
            "",
            "123-starts-with-digit",
            "sec-1-1</script><script>alert(1)</script>",
            'sec-1-1"onload="alert(1)',
            "sec-1-1#extra",
            "../sec-1-1",
            "sec 1 1",
        ]
        for bad_a in bad_anchors:
            with self.subTest(bad_anchor=bad_a):
                with self.assertRaises(ValueError):
                    lr.validate_safe_anchor_id(bad_a)

        # Defense-in-depth script JSON escaping
        escaped_js = lr.json_for_html_script({"k": "</script><!--&"})
        self.assertNotIn("</script>", escaped_js)
        self.assertNotIn("<!--", escaped_js)
        self.assertIn("\\u003c/script\\u003e", escaped_js)

    def test_dom_verifier_catches_cross_file_missing_anchors_and_in_page_collisions(self) -> None:
        custom_spec = {
            "active_redirects": lr.flatten_redirect_map(
                {
                    "10_old.html": {
                        "default": "12_sft.html",
                        "fragments": {
                            "sec-10-1": "sec-12-1",
                            "sec-10-4": "13_rl.html#sec-13-2",
                            "e10-15": "13_rl.html#e13-05",
                        },
                    }
                },
                canonical_htmls={"00_math.html", "12_sft.html", "13_rl.html"},
            ),
            "in_page_fragment_redirects": {
                "00_math.html": {"sec-0-2-6": ("13_rl.html", "sec-13-1")},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            site = Path(td) / "site"
            site.mkdir()
            (site / "10_old.html").write_text(
                lr.render_legacy_redirect_html_from_entry(
                    "12_sft.html",
                    custom_spec["active_redirects"]["10_old.html"]["fragments"],
                    english=False,
                ),
                encoding="utf-8",
            )
            in_page_script = lr.render_in_page_fragment_redirect_script(
                "00_math.html", custom_spec["in_page_fragment_redirects"]
            )
            (site / "00_math.html").write_text(
                f'<html><body><a id="sec-0-1"></a>{in_page_script}</body></html>',
                encoding="utf-8",
            )
            (site / "12_sft.html").write_text(
                '<html><body><h2 id="sec-12-1">SFT</h2></body></html>',
                encoding="utf-8",
            )
            (site / "13_rl.html").write_text(
                '<html><body><a name="sec-13-1"></a><h2 id="sec-13-2">RL</h2><a id="e13-05"></a></body></html>',
                encoding="utf-8",
            )

            errs_ok: list[str] = []
            quality_check.check_legacy_redirects(site, errs_ok, english=False, redirect_spec=custom_spec)
            self.assertEqual(errs_ok, [])

            # Break cross-file exercise anchor #e13-05 -> must fail closed
            (site / "13_rl.html").write_text(
                '<html><body><a name="sec-13-1"></a><h2 id="sec-13-2">RL</h2></body></html>',
                encoding="utf-8",
            )
            errs_missing_ex: list[str] = []
            quality_check.check_legacy_redirects(site, errs_missing_ex, english=False, redirect_spec=custom_spec)
            self.assertTrue(any("13_rl.html#e13-05" in e for e in errs_missing_ex), errs_missing_ex)

            # Put relocated #sec-0-2-6 back onto 00_math.html -> must fail closed on stale anchor collision
            (site / "13_rl.html").write_text(
                '<html><body><a name="sec-13-1"></a><h2 id="sec-13-2">RL</h2><a id="e13-05"></a></body></html>',
                encoding="utf-8",
            )
            (site / "00_math.html").write_text(
                f'<html><body><a id="sec-0-2-6"></a>{in_page_script}</body></html>',
                encoding="utf-8",
            )
            errs_collision: list[str] = []
            quality_check.check_legacy_redirects(site, errs_collision, english=False, redirect_spec=custom_spec)
            self.assertTrue(any("still present in DOM" in e for e in errs_collision), errs_collision)


class TestCrossFileEvidenceRelocator(unittest.TestCase):
    def _build_split_workspace(self, root: Path) -> dict[str, str]:
        for sub in (
            "scripts",
            "reports",
            "chapters",
            "chapters_en",
            "codes/chapters/ch00/research",
            "codes/chapters/ch00/research_en",
        ):
            (root / sub).mkdir(parents=True, exist_ok=True)

        # Post-migration manifest: ch00 kept, old ch10 split into ch12 + ch13, hb06 renamed to 06b_catalog.md
        manifest = {
            "chapters": [
                {"id": "ch00", "file": "00_math.md", "html": "00_math.html", "authored": True},
                {"id": "ch12", "file": "12_sft.md", "html": "12_sft.html", "authored": True},
                {"id": "ch13", "file": "13_rl.md", "html": "13_rl.html", "authored": True},
                {"id": "appendix_b", "file": "22_appendix-guide.md", "html": "22_appendix-guide.html", "authored": True},
            ],
            "research_handbooks": [
                {"id": "hb06", "file": "06b_catalog.md", "html": "06b_catalog.html", "authored": True},
            ],
        }
        (root / "scripts/book_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (root / "reports/reference_titles.json").write_text(
            json.dumps(
                {
                    "2401.00001": "Math Paper",
                    "2402.00002": "SFT Paper",
                    "2403.00003": "Audio RL Paper",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # Pre-migration passages:
        # - 2401.00001 was in old 00_math.md:10 (moved to 13_rl.md:4 in §13.1!)
        # - 2402.00002 was in old 10_sft_rl.md:3 (moved to 12_sft.md:5)
        # - 2403.00003 was in old 10_sft_rl.md:8-9 (moved to 13_rl.md:8-9)
        p1_zh = "强化学习重要性采样裁剪见 arXiv:2401.00001v1 推导。"
        p1_en = "RL importance sampling clipping follows arXiv:2401.00001v1."
        p2_zh = "离线偏好对齐回放比率见 arXiv:2402.00002v2 实测 22.5%。"
        p2_en = "Offline preference replay ratio follows arXiv:2402.00002v2 at 22.5%."
        p3_zh_a = "在线组相对策略优化见 arXiv:2403.00003v1："
        p3_zh_b = "其序列归一化消除了长度偏置 14.8%。"
        p3_en_a = "Online group relative policy optimization in arXiv:2403.00003v1:"
        p3_en_b = "Its sequence normalization removes 14.8% length bias."

        (root / "chapters/00_math.md").write_text("# 第0章\n\n保留信号基础。\n", encoding="utf-8")
        (root / "chapters_en/00_math.md").write_text("# Ch 0\n\nRetained signal basics.\n", encoding="utf-8")

        (root / "chapters/12_sft.md").write_text(
            f"# 第12章\n\n导言\n\n{p2_zh}\n", encoding="utf-8"
        )
        (root / "chapters_en/12_sft.md").write_text(
            f"# Ch 12\n\nIntro\n\n{p2_en}\n", encoding="utf-8"
        )

        (root / "chapters/13_rl.md").write_text(
            f"# 第13章\n\n## 13.1 RL基石\n{p1_zh}\n\n## 13.2 在线RL\n\n{p3_zh_a}\n{p3_zh_b}\n",
            encoding="utf-8",
        )
        (root / "chapters_en/13_rl.md").write_text(
            f"# Ch 13\n\n## 13.1 RL Starter\n{p1_en}\n\n## 13.2 Online RL\n\n{p3_en_a}\n{p3_en_b}\n",
            encoding="utf-8",
        )

        (root / "chapters/22_appendix-guide.md").write_text(
            "# 附录B\n\n## 22.2 路线\n正文核心结论 99.1%。\n### 22.2.5 延伸阅读书单\n仅书单引用 99.1%。\n",
            encoding="utf-8",
        )
        (root / "chapters_en/22_appendix-guide.md").write_text(
            "# Appendix B\n\n## 22.2 Path\nBody core finding 99.1%.\n### 22.2.5 Reading List\nReading list only 99.1%.\n",
            encoding="utf-8",
        )

        # Build paper_readings.tsv pointing to OLD pre-split/pre-move locations!
        paper_rows = []
        for old_zh, old_en, ref, src, z_span, e_span in [
            ("chapters/00_math.md:10", "chapters_en/00_math.md:10", "2401.00001v1", "https://arxiv.org/abs/2401.00001v1", p1_zh, p1_en),
            ("chapters/10_sft_rl.md:3", "chapters_en/10_sft_rl.md:3", "2402.00002v2", "https://arxiv.org/abs/2402.00002v2", p2_zh, p2_en),
            ("chapters/10_sft_rl.md:8-9", "chapters_en/10_sft_rl.md:8-9", "2403.00003v1", "https://arxiv.org/abs/2403.00003v1", f"{p3_zh_a}\n{p3_zh_b}", f"{p3_en_a}\n{p3_en_b}"),
        ]:
            row = {
                "zh": old_zh,
                "en": old_en,
                "reference": ref,
                "source": src,
                "locator": "Section 3",
                "claim": "Verified claim",
                "boundary": "Verified boundary",
                "verdict_at_review": "supported",
                "passage": "unchanged",
                "reading_sha256": "",
            }
            row["reading_sha256"] = reloc.paper_record_digest(row, [z_span, e_span])
            paper_rows.append(row)

        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=reloc.PAPER_FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(paper_rows)
        (root / "reports/paper_readings.tsv").write_text(buf.getvalue(), encoding="utf-8")

        # Build catalog_readings.tsv pointing to OLD HB-06 filename 06_old.md
        cat_zh_lines = ["# HB-06 Catalog"]
        cat_en_lines = ["# HB-06 Catalog"]
        cat_rows = []
        for idx, cid in enumerate(sorted(reloc.EXPECTED_CATALOG_IDS), start=2):
            zl = f"| **{cid}** | 数据集 {cid} | 100 h |"
            el = f"| **{cid}** | Dataset {cid} | 100 h |"
            cat_zh_lines.append(zl)
            cat_en_lines.append(el)
            crow = {
                "id": cid,
                "zh": f"codes/chapters/ch00/research/06_old.md:{idx}",
                "en": f"codes/chapters/ch00/research_en/06_old.md:{idx}",
                "name": f"Dataset {cid}",
                "source": "https://example.org/dataset",
                "locator": "Table 1",
                "finding": "Verified",
                "scope": "source_read",
                "reading_sha256": "",
            }
            crow["reading_sha256"] = reloc.catalog_record_digest(crow, [zl, el])
            cat_rows.append(crow)
        (root / "codes/chapters/ch00/research/06b_catalog.md").write_text("\n".join(["# Header", *cat_zh_lines]) + "\n", encoding="utf-8")
        (root / "codes/chapters/ch00/research_en/06b_catalog.md").write_text("\n".join(["# Header", *cat_en_lines]) + "\n", encoding="utf-8")
        cbuf = io.StringIO()
        cw = csv.DictWriter(cbuf, fieldnames=reloc.CATALOG_COLUMNS, delimiter="\t", lineterminator="\n")
        cw.writeheader()
        cw.writerows(cat_rows)
        (root / "reports/catalog_readings.tsv").write_text(cbuf.getvalue(), encoding="utf-8")

        # Build claim_readings.json with old "ch10" split across ch12 and ch13, ch00 -> ch13, plus appendix_b 22.2.5 exclusion
        claims = []
        for cid, old_doc, ref, tokens, z_line, e_line in [
            ("claim-math-to-rl", "ch00", "2401.00001v1", ["2401.00001v1"], p1_zh, p1_en),
            ("claim-sft-part", "ch10", "2402.00002v2", ["2402.00002v2", "22.5%"], p2_zh, p2_en),
            ("claim-rl-part", "ch10", None, ["14.8%"], p3_zh_b, p3_en_b),
            ("claim-app-b-reading-list-guard", "appendix_b", None, ["99.1%"], "正文核心结论 99.1%。", "Body core finding 99.1%."),
        ]:
            c_entry: dict = {
                "id": cid,
                "document": old_doc,
                "review": "source_read",
                "same_line": tokens,
                "ordered": True,
                "claim": f"Claim {cid}",
                "text_sha256": {"zh": _sha256_text(z_line), "en": _sha256_text(e_line)},
            }
            if ref:
                c_entry["reference"] = ref
            c_entry["reading_sha256"] = reloc.claim_record_digest(c_entry)
            claims.append(c_entry)
        (root / "reports/claim_readings.json").write_text(
            json.dumps({"schema": 2, "claims": claims}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return {"p2_zh": p2_zh, "p2_en": p2_en, "p3_zh_b": p3_zh_b, "p3_en_b": p3_en_b}

    def test_rename_map_and_cross_file_split_relocate_all_three_ledgers_and_reseal(self) -> None:
        # Mode A: pure --cross-file relocation without rename-map
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            TestCrossFileEvidenceRelocator()._build_split_workspace(root)

            # Without --cross-file or --rename-map, old paths/doc_ids fail closed
            rep_fail = reloc.relocate_workspace(root, mode="check")
            self.assertEqual(rep_fail.status, "error")

            rep_apply = reloc.relocate_workspace(root, mode="apply", cross_file=True)
            self.assertEqual(rep_apply.status, "relocated", rep_apply.errors)
            self.assertEqual(rep_apply.errors, [])
            self.assertEqual(rep_apply.ledgers["paper"].relocated_count, 3)
            self.assertEqual(rep_apply.ledgers["catalog"].relocated_count, 176)
            self.assertEqual(rep_apply.ledgers["claim"].relocated_count, 3)

            # Standard strict --check (no cross-file, no rename-map) must now pass with 0 drift!
            rep_post = reloc.relocate_workspace(root, mode="check")
            self.assertEqual(rep_post.status, "ok", rep_post.errors)
            self.assertEqual(rep_post.relocated_count, 0)

            updated_claims = {
                c["id"]: c
                for c in json.loads((root / "reports/claim_readings.json").read_text(encoding="utf-8"))["claims"]
            }
            self.assertEqual(updated_claims["claim-math-to-rl"]["document"], "ch13")
            self.assertEqual(updated_claims["claim-sft-part"]["document"], "ch12")
            self.assertEqual(updated_claims["claim-rl-part"]["document"], "ch13")
            for c in updated_claims.values():
                self.assertEqual(c["reading_sha256"], reloc.claim_record_digest(c))

        # Mode B: explicit --rename-map JSON file (1->2 chapter split + partial move)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            TestCrossFileEvidenceRelocator()._build_split_workspace(root)
            rmap_path = root / "rename_map.json"
            rmap_path.write_text(
                json.dumps(
                    {
                        "files": {
                            "00_math.md": ["00_math.md", "13_rl.md"],
                            "10_sft_rl.md": ["12_sft.md", "13_rl.md"],
                            "06_old.md": "06b_catalog.md",
                        },
                        "documents": {
                            "ch00": ["ch00", "ch13"],
                            "ch10": ["ch12", "ch13"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            rc = reloc.main(["--apply", "--root", str(root), "--rename-map", str(rmap_path), "--quiet"])
            self.assertEqual(rc, 0)
            self.assertEqual(reloc.main(["--check", "--root", str(root), "--quiet"]), 0)

    def test_cross_file_fails_closed_on_ambiguity_text_mutation_asymmetric_split_and_bad_map(self) -> None:
        # 1. Duplicate identical passage across split chapters -> ambiguous fail-closed
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            texts = self._build_split_workspace(root)
            (root / "chapters/13_rl.md").write_text(
                (root / "chapters/13_rl.md").read_text(encoding="utf-8") + f"\n{texts['p2_zh']}\n",
                encoding="utf-8",
            )
            (root / "chapters_en/13_rl.md").write_text(
                (root / "chapters_en/13_rl.md").read_text(encoding="utf-8") + f"\n{texts['p2_en']}\n",
                encoding="utf-8",
            )
            rep = reloc.relocate_workspace(root, ledgers=("paper",), mode="apply", cross_file=True)
            self.assertEqual(rep.status, "error")
            self.assertTrue(any(e.kind == "ambiguous" for e in rep.errors), rep.errors)

        # 2. Single-digit mutation in relocated passage -> missing_or_modified fail-closed
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            TestCrossFileEvidenceRelocator()._build_split_workspace(root)
            (root / "chapters/12_sft.md").write_text(
                (root / "chapters/12_sft.md").read_text(encoding="utf-8").replace("22.5%", "22.6%"),
                encoding="utf-8",
            )
            rep_mut = reloc.relocate_workspace(root, ledgers=("paper", "claim"), mode="apply", cross_file=True)
            self.assertEqual(rep_mut.status, "error")
            self.assertTrue(all(e.kind == "missing_or_modified" for e in rep_mut.errors), rep_mut.errors)

        # 3. Asymmetric bilingual split (ZH in ch12, EN accidentally placed in ch13) -> fail-closed
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            texts = self._build_split_workspace(root)
            (root / "chapters_en/12_sft.md").write_text("# Ch 12\n\nIntro only.\n", encoding="utf-8")
            (root / "chapters_en/13_rl.md").write_text(
                (root / "chapters_en/13_rl.md").read_text(encoding="utf-8") + f"\n{texts['p2_en']}\n",
                encoding="utf-8",
            )
            rep_asym = reloc.relocate_workspace(root, ledgers=("claim",), mode="apply", cross_file=True)
            self.assertEqual(rep_asym.status, "error")
            self.assertTrue(any("bilingual document mismatch" in e.message for e in rep_asym.errors), rep_asym.errors)

        # 4. Path traversal or control character in rename_map -> fail-closed
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            TestCrossFileEvidenceRelocator()._build_split_workspace(root)
            for bad_map in (
                {"../evil.md": "chapters/12_sft.md"},
                {"chapters/10_sft\trl.md": "chapters/12_sft.md"},
                {"10_sft_rl.md": "99_unregistered.md"},
                {"ch10": ["unknown_doc_id"]},
            ):
                rep_bad = reloc.relocate_workspace(root, ledgers=("paper",), mode="check", rename_map=bad_map)
                self.assertEqual(rep_bad.status, "error", bad_map)

    def test_appendix_b_reading_list_heading_regex_works_across_renumbering(self) -> None:
        sample = [
            "## 22.2 学习路线",
            "正文断言 A",
            "### 22.2.5 延伸阅读",
            "书单条目 B",
            "### 22.2.6 排障",
            "正文断言 C",
        ]
        reloc_ctx = [(n, ctx) for n, _, ctx in reloc._line_contexts("appendix_b", sample)]
        rev_ctx = [(n, ctx) for n, _, ctx in review_evidence.line_contexts("appendix_b", sample)]
        expected = [(1, "body"), (2, "body"), (3, "reading_list"), (4, "reading_list"), (5, "body"), (6, "body")]
        self.assertEqual(reloc_ctx, expected)
        self.assertEqual(rev_ctx, expected)


class TestManifestCodePkgAndDigestDecoupling(unittest.TestCase):
    def test_manifest_code_pkg_validation_positive_and_negative(self) -> None:
        manifest = mu.load_manifest()
        if IS_V4_ACTIVE:
            expected_none_ids = {"overview", "ch00c", "ch47", "ch48"}
        elif IS_V3_ACTIVE:
            expected_none_ids = {"overview", "ch00c", "ch30"}
        else:
            expected_none_ids = {"overview"}
        actual_none_ids: set[str] = set()
        for ch in mu.authored_chapters(manifest):
            pkg = mu.validate_chapter_code_pkg(ch, root=ROOT)
            if pkg is None:
                actual_none_ids.add(ch["id"])
            else:
                self.assertNotIn(ch["id"], expected_none_ids)
        self.assertEqual(actual_none_ids, expected_none_ids)

        with self.assertRaisesRegex(ValueError, "missing required 'code_pkg'"):
            mu.validate_chapter_code_pkg({"id": "ch01"}, root=ROOT)
        with self.assertRaisesRegex(ValueError, "invalid code_pkg"):
            mu.validate_chapter_code_pkg({"id": "ch01", "code_pkg": "../ch01"}, root=ROOT)
        with self.assertRaisesRegex(ValueError, "directory missing"):
            mu.validate_chapter_code_pkg({"id": "ch01", "code_pkg": "ch99"}, root=ROOT)

    def test_pdf_source_digest_is_invariant_to_code_pkg_but_sensitive_to_print_fields(self) -> None:
        manifest = mu.load_manifest()
        zh_base = build_pdf.pdf_source_digest(manifest)
        en_base = build_pdf_en.pdf_en_source_digest(manifest)

        mutated_pkg = copy.deepcopy(manifest)
        for ch in mutated_pkg["chapters"]:
            if ch["id"] == "ch04":
                ch["code_pkg"] = "ch06"
            elif ch["id"] == "ch11":
                ch["code_pkg"] = "ch10"
        self.assertEqual(build_pdf.pdf_source_digest(mutated_pkg), zh_base)
        self.assertEqual(build_pdf_en.pdf_en_source_digest(mutated_pkg), en_base)

        mutated_title = copy.deepcopy(manifest)
        mutated_title["chapters"][0]["title_zh"] += "（测试改动）"
        self.assertNotEqual(build_pdf.pdf_source_digest(mutated_title), zh_base)
        self.assertNotEqual(build_pdf_en.pdf_en_source_digest(mutated_title), en_base)

        if mu.workflow_stage(manifest) == "zh_rewrite" and IS_V4_ACTIVE:
            # bilingual_release must still fail closed on missing v4 chapters_en files
            release_manifest = copy.deepcopy(manifest)
            release_manifest["workflow_stage"] = "bilingual_release"
            with self.assertRaises(FileNotFoundError):
                build_pdf_en.pdf_en_source_digest(release_manifest)

    def test_portable_figure_asr_manifest_slice_positive_and_negative_tamper(self) -> None:
        manifest_path = ROOT / "scripts/book_manifest.json"
        self.assertTrue(pfrc._book_manifest_matches_pinned_asr_slice(manifest_path))

        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            tmp_p = Path(td) / "book_manifest.json"
            # Adding/reordering chapters or changing code_pkg must NOT break fig26/fig67 provenance
            data_opt_c = copy.deepcopy(data)
            data_opt_c["chapters"].append(copy.deepcopy(data_opt_c["chapters"][12]))
            data_opt_c["chapters"][-1]["id"] = "ch24_extra"
            data_opt_c["chapters"][-1]["file"] = "24_extra-synthetic-topic.md"
            data_opt_c["chapters"][-1]["html"] = "24_extra-synthetic-topic.html"
            data_opt_c["chapters"][-1]["code_pkg"] = "ch10"
            tmp_p.write_text(json.dumps(data_opt_c, ensure_ascii=False), encoding="utf-8")
            self.assertTrue(pfrc._book_manifest_matches_pinned_asr_slice(tmp_p))

            # Tampering with denylisted_arxiv_ids, retired_acronyms, or figures MUST fail closed
            for field_to_tamper in ("denylisted_arxiv_ids", "retired_acronyms", "figures"):
                tampered = copy.deepcopy(data)
                if field_to_tamper == "figures":
                    tampered["figures"][0]["file"] = "figures/fig00_tampered.png"
                else:
                    tampered[field_to_tamper].append("TAMPERED_ENTRY")
                tmp_p.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
                self.assertFalse(
                    pfrc._book_manifest_matches_pinned_asr_slice(tmp_p),
                    f"Expected tamper rejection on {field_to_tamper}",
                )


    def test_redteam_regressions_inpage_cycles_proto_keys_claim_version_conflict_and_3way_cycle(self) -> None:
        # 1. [P1-A1] in_page_fragment_redirects 2-hop chain and cross-page cycle must fail closed
        canon = {"01_a.html", "02_b.html", "03_c.html"}
        for bad_inpage in (
            {"01_a.html": {"sec-1-1": "02_b.html#sec-2-1"}, "02_b.html": {"sec-2-1": "01_a.html#sec-1-1"}},
            {"01_a.html": {"sec-1-1": "02_b.html#sec-2-1"}, "02_b.html": {"sec-2-1": "03_c.html#sec-3-1"}},
        ):
            with self.assertRaisesRegex(ValueError, "Unflattened multi-hop or cyclic in_page_fragment_redirects"):
                lr.normalize_in_page_fragment_redirects(bad_inpage, active_redirects={}, canonical_htmls=canon)

        # 2. [P2-A5] Reserved JS Object.prototype property names rejected as anchor IDs
        for proto_key in ("constructor", "toString", "valueOf", "hasOwnProperty", "prototype"):
            with self.assertRaises(ValueError):
                lr.validate_safe_anchor_id(proto_key)

        # 3. [P2-A3] _book_manifest_matches_pinned_asr_slice rejects duplicate chapter id, path traversal, or ch99
        base_manifest = json.loads((ROOT / "scripts/book_manifest.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            scripts_dir = Path(td) / "scripts"
            scripts_dir.mkdir()
            (Path(td) / "codes/chapters/ch00").mkdir(parents=True)
            for idx, mut_fn in enumerate([
                lambda d: d["chapters"][1].__setitem__("id", d["chapters"][0]["id"]),
                lambda d: d["chapters"][1].__setitem__("file", "../evil.md"),
                lambda d: d["chapters"][1].__setitem__("code_pkg", "ch99"),
            ]):
                bad_m = copy.deepcopy(base_manifest)
                mut_fn(bad_m)
                p = scripts_dir / "book_manifest.json"
                p.write_text(json.dumps(bad_m, ensure_ascii=False), encoding="utf-8")
                self.assertFalse(pfrc._book_manifest_matches_pinned_asr_slice(p), f"case {idx}")

        # 4. [P1-B1] Conflicting arXiv version inside matched target doc caught on --dry-run --cross-file
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            TestCrossFileEvidenceRelocator()._build_split_workspace(root)
            # Append a second body line in chapters/12_sft.md matching ["2402.00002v2", "22.5%"] AND citing conflicting v1
            (root / "chapters/12_sft.md").write_text(
                (root / "chapters/12_sft.md").read_text(encoding="utf-8")
                + "\n另一处同句比较 arXiv:2402.00002v2 与旧版 arXiv:2402.00002v1 的 22.5% 结果。\n",
                encoding="utf-8",
            )
            rep_dry = reloc.relocate_workspace(root, ledgers=("claim",), mode="dry-run", cross_file=True)
            self.assertEqual(rep_dry.status, "error")
            self.assertTrue(any("conflicting arXiv version" in e.message for e in rep_dry.errors), rep_dry.errors)

        # 5. [P1-B2] --rename-map with files only (no 'documents') when claim ledger is selected fails closed with clear schema error
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            TestCrossFileEvidenceRelocator()._build_split_workspace(root)
            rep_nodoc = reloc.relocate_workspace(
                root,
                ledgers=("claim",),
                mode="dry-run",
                rename_map={"files": {"10_sft_rl.md": ["12_sft.md", "13_rl.md"]}},
                cross_file=False,
            )
            self.assertEqual(rep_nodoc.status, "error")
            self.assertTrue(any("without 'documents' mapping" in e.message for e in rep_nodoc.errors), rep_nodoc.errors)

        # 6. 3-way cyclic chapter permutation (ch04 -> ch06, ch05 -> ch04, ch06 -> ch05) reuses old doc_ids simultaneously
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for sub in ("scripts", "reports", "chapters", "chapters_en"):
                (root / sub).mkdir(parents=True)
            manifest = {
                "chapters": [
                    {"id": "ch04", "file": "04_asr.md", "html": "04_asr.html", "authored": True},
                    {"id": "ch05", "file": "05_tts.md", "html": "05_tts.html", "authored": True},
                    {"id": "ch06", "file": "06_omni.md", "html": "06_omni.html", "authored": True},
                ],
                "research_handbooks": [],
            }
            (root / "scripts/book_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (root / "reports/reference_titles.json").write_text("{}", encoding="utf-8")
            lines_by_new = {
                "ch04": ("原05章ASR精确结论 11.1%。", "Old Ch05 ASR exact claim 11.1%."),
                "ch05": ("原06章TTS精确结论 22.2%。", "Old Ch06 TTS exact claim 22.2%."),
                "ch06": ("原04章多流精确结论 33.3%。", "Old Ch04 Omni exact claim 33.3%."),
            }
            for ch in manifest["chapters"]:
                zl, el = lines_by_new[ch["id"]]
                (root / "chapters" / ch["file"]).write_text(f"# H\n\n{zl}\n", encoding="utf-8")
                (root / "chapters_en" / ch["file"]).write_text(f"# H\n\n{el}\n", encoding="utf-8")
            # Pre-permutation claims: old ch04 had 33.3%, old ch05 had 11.1%, old ch06 had 22.2%
            claims = []
            for cid, old_doc, tok, new_doc in [
                ("c-omni", "ch04", "33.3%", "ch06"),
                ("c-asr", "ch05", "11.1%", "ch04"),
                ("c-tts", "ch06", "22.2%", "ch05"),
            ]:
                zl, el = lines_by_new[new_doc]
                row = {
                    "id": cid,
                    "document": old_doc,
                    "review": "source_read",
                    "same_line": [tok],
                    "ordered": True,
                    "claim": cid,
                    "text_sha256": {"zh": _sha256_text(zl), "en": _sha256_text(el)},
                }
                row["reading_sha256"] = reloc.claim_record_digest(row)
                claims.append(row)
            (root / "reports/claim_readings.json").write_text(
                json.dumps({"schema": 2, "claims": claims}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            rep_3way = reloc.relocate_workspace(
                root,
                ledgers=("claim",),
                mode="apply",
                rename_map={"documents": {"ch04": "ch06", "ch05": "ch04", "ch06": "ch05"}},
            )
            self.assertEqual(rep_3way.status, "relocated", rep_3way.errors)
            self.assertEqual(rep_3way.relocated_count, 3)
            self.assertEqual(reloc.relocate_workspace(root, ledgers=("claim",), mode="check").status, "ok")


    def test_a1_bilingual_site_only_invariance_vs_shared_render_and_asset_sensitivity(self) -> None:
        # 1. Static AST isolation: build_pdf.py and build_pdf_en.py must NOT import or hash build_site{,_en} or legacy_redirects
        forbidden_tokens = {"build_site", "build_site_en", "legacy_redirects", "site_search"}
        for pdf_script in (ROOT / "scripts/build_pdf.py", ROOT / "scripts/build_pdf_en.py"):
            src = pdf_script.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pdf_script))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for tok in forbidden_tokens:
                            self.assertNotIn(tok, alias.name, f"{pdf_script.name} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for tok in forbidden_tokens:
                        self.assertNotIn(tok, node.module, f"{pdf_script.name} imports from {node.module}")
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for tok in ("build_site.py", "build_site_en.py", "legacy_redirects.py", "legacy_redirects.json"):
                        self.assertNotIn(tok, node.value, f"{pdf_script.name} references site-only file {node.value!r}")

        # Verify shared_content_render symbols match build_site re-exports identically
        for sym in (
            "render_markdown",
            "enhance_details",
            "anchor_numbered_equations",
            "link_equation_references",
            "link_figure_references",
        ):
            self.assertIs(getattr(build_pdf, sym), getattr(shared_content_render, sym))
            self.assertIs(getattr(build_site, sym), getattr(shared_content_render, sym))

        # 2. Cross-OS zero-symlink isolated workspace testing real on-disk mutations across ZH & EN
        real_manifest = mu.load_manifest()
        ch0 = copy.deepcopy(mu.chapter_by_id("ch01", real_manifest))
        hb0 = copy.deepcopy(mu.authored_research(real_manifest)[0])
        fig0 = copy.deepcopy(mu.authored_figures(real_manifest)[0])
        fig_name = Path(fig0["file"]).name

        mini_manifest = {
            **real_manifest,
            "chapters": [ch0],
            "research_handbooks": [hb0],
            "figures": [fig0],
        }

        files_to_copy = [
            "scripts/legacy_redirects.json",
            "scripts/legacy_redirects.py",
            "scripts/build_site.py",
            "scripts/build_site_en.py",
            "scripts/shared_content_render.py",
            "scripts/build_markdown_helpers.py",
            "scripts/site_search.py",
            "scripts/build_pdf.py",
            "scripts/build_pdf_en.py",
            "scripts/pdf_optimize.py",
            "scripts/pdf_input_identity.py",
            "scripts/pdf_math.js",
            "scripts/inline_layout.js",
            "scripts/publication_inputs.py",
            "docs/glossary.md",
            f"chapters/{ch0['file']}",
            f"chapters_en/{ch0['file']}",
            f"codes/chapters/ch00/research/{hb0['file']}",
            f"codes/chapters/ch00/research_en/{hb0['file']}",
            f"figures/{fig_name}",
            f"figures_en/{fig_name}",
        ]

        with tempfile.TemporaryDirectory() as td:
            wroot = Path(td)
            for rel in files_to_copy:
                dst = wroot / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, dst)
            for home_dir in ("scripts/course_home", "scripts/course_home_en", "scripts/vendor/mathjax-3.2.2"):
                shutil.copytree(ROOT / home_dir, wroot / home_dir)
            (wroot / "scripts/book_manifest.json").write_text(
                json.dumps(mini_manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            def digests(m: dict | None = None) -> tuple[str, str, str, str]:
                cfg = m if m is not None else mu.load_manifest(wroot)
                return (
                    build_site.site_source_digest(cfg, root=wroot),
                    build_site_en.site_en_source_digest(cfg, root=wroot),
                    build_pdf.pdf_source_digest(cfg, root=wroot),
                    build_pdf_en.pdf_en_source_digest(cfg, root=wroot),
                )

            base_sz, base_se, base_pz, base_pe = digests()

            def check_mutation(
                rel_path: str,
                append_bytes: bytes,
                *,
                expect_site_zh: bool,
                expect_site_en: bool,
                expect_pdf_zh: bool,
                expect_pdf_en: bool,
            ) -> None:
                target = wroot / rel_path
                orig = target.read_bytes()
                try:
                    target.write_bytes(orig + append_bytes)
                    sz, se, pz, pe = digests()
                    self.assertEqual(sz != base_sz, expect_site_zh, f"{rel_path}: site_zh")
                    self.assertEqual(se != base_se, expect_site_en, f"{rel_path}: site_en")
                    self.assertEqual(pz != base_pz, expect_pdf_zh, f"{rel_path}: pdf_zh")
                    self.assertEqual(pe != base_pe, expect_pdf_en, f"{rel_path}: pdf_en")
                finally:
                    target.write_bytes(orig)
                self.assertEqual(digests(), (base_sz, base_se, base_pz, base_pe))

            # A. Site-only mutations: PDF digests MUST stay invariant while site digests MUST update
            check_mutation(
                "scripts/build_site.py",
                b"\n# site-only redirect / topbar / publish tweak\n",
                expect_site_zh=True,
                expect_site_en=True,
                expect_pdf_zh=False,
                expect_pdf_en=False,
            )
            check_mutation(
                "scripts/build_site_en.py",
                b"\n# site_en-only shell tweak\n",
                expect_site_zh=False,
                expect_site_en=True,
                expect_pdf_zh=False,
                expect_pdf_en=False,
            )
            check_mutation(
                "scripts/legacy_redirects.json",
                b" ",
                expect_site_zh=True,
                expect_site_en=True,
                expect_pdf_zh=False,
                expect_pdf_en=False,
            )
            check_mutation(
                "scripts/legacy_redirects.py",
                b"\n# redirect helper comment\n",
                expect_site_zh=True,
                expect_site_en=True,
                expect_pdf_zh=False,
                expect_pdf_en=False,
            )
            check_mutation(
                "scripts/site_search.py",
                b"\n# offline search UI tweak\n",
                expect_site_zh=True,
                expect_site_en=True,
                expect_pdf_zh=False,
                expect_pdf_en=False,
            )
            check_mutation(
                "docs/glossary.md",
                b"\n",
                expect_site_zh=True,
                expect_site_en=True,
                expect_pdf_zh=False,
                expect_pdf_en=False,
            )

            # Mutating only code_pkg in book_manifest.json on disk: site digests change, PDF digests stay invariant
            orig_bm = (wroot / "scripts/book_manifest.json").read_bytes()
            try:
                m_pkg = copy.deepcopy(mini_manifest)
                m_pkg["chapters"][0]["code_pkg"] = "ch05"
                (wroot / "scripts/book_manifest.json").write_text(
                    json.dumps(m_pkg, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                sz, se, pz, pe = digests()
                self.assertNotEqual(sz, base_sz)
                self.assertNotEqual(se, base_se)
                self.assertEqual(pz, base_pz)
                self.assertEqual(pe, base_pe)
            finally:
                (wroot / "scripts/book_manifest.json").write_bytes(orig_bm)

            # B. Shared-rendering & real PDF inputs: PDF digests MUST update in both languages (or target edition)
            for shared_rel in (
                "scripts/shared_content_render.py",
                "scripts/build_markdown_helpers.py",
                "scripts/inline_layout.js",
            ):
                check_mutation(
                    shared_rel,
                    b"\n/* shared render change */\n",
                    expect_site_zh=True,
                    expect_site_en=True,
                    expect_pdf_zh=True,
                    expect_pdf_en=True,
                )

            for pdf_shared_rel in (
                "scripts/build_pdf.py",
                "scripts/pdf_optimize.py",
                "scripts/pdf_input_identity.py",
                "scripts/pdf_math.js",
            ):
                check_mutation(
                    pdf_shared_rel,
                    b"\n/* pdf engine change */\n",
                    expect_site_zh=False,
                    expect_site_en=False,
                    expect_pdf_zh=True,
                    expect_pdf_en=True,
                )

            check_mutation(
                "scripts/build_pdf_en.py",
                b"\n# en print css tweak\n",
                expect_site_zh=False,
                expect_site_en=False,
                expect_pdf_zh=False,
                expect_pdf_en=True,
            )
            check_mutation(
                f"chapters/{ch0['file']}",
                b"\n",
                expect_site_zh=True,
                expect_site_en=False,
                expect_pdf_zh=True,
                expect_pdf_en=False,
            )
            check_mutation(
                f"chapters_en/{ch0['file']}",
                b"\n",
                expect_site_zh=False,
                expect_site_en=True,
                expect_pdf_zh=False,
                expect_pdf_en=True,
            )
            check_mutation(
                f"figures/{fig_name}",
                b"\x00",
                expect_site_zh=True,
                expect_site_en=False,
                expect_pdf_zh=True,
                expect_pdf_en=False,
            )
            check_mutation(
                f"figures_en/{fig_name}",
                b"\x00",
                expect_site_zh=False,
                expect_site_en=True,
                expect_pdf_zh=False,
                expect_pdf_en=True,
            )


if __name__ == "__main__":
    unittest.main()
