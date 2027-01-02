#!/usr/bin/env python3
"""Regression & acceptance tests for V2 intelligent search, bilingual glossary app,
and 6-tab live ecosystem workbench.

Covers:
  1. scripts/site_data_bundle.py SSOT enrichment (glossary_ssot, symbols_ssot,
     all 6 commercial pricing tables, errata changelog, backward compatibility).
  2. scripts/site_search.py build-side & Node client-side tokenization, Chinese
     interrogative stopword stripping, CJK/Latin boundary splitting, 2-gram +
     relaxed BM25 scoring, 96 beginner QA direct answers, standalone exercise
     indexing, zero-CJK English invariant, and mandatory 5-query Node benchmark.
  3. scripts/site_assets/glossary_app.js & scripts/site_assets/ecosystem_app.js
     Node syntax checks (`node --check`), XSS/CDN safety invariants, and pure
     logic verification (search ranking, lab filtering, 4D scenario wizard,
     3-track calculator, 6-tab hash aliases, and commercial pricing formatters).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parent.parent

from scripts import manifest_utils
from scripts import site_data_bundle as sdb
from scripts import site_search

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
FORBIDDEN_CDN_RE = re.compile(
    r"cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com|fonts\.googleapis\.com|polyfill\.io",
    re.IGNORECASE,
)


def _load_manifest() -> dict:
    return json.loads((ROOT / "scripts" / "book_manifest.json").read_text(encoding="utf-8"))


class TestV2DataBundleCompleteness(unittest.TestCase):
    """Verify site_data_bundle.py packages SSOT glossary/symbols, 6 pricing tables, and errata."""

    def test_check_data_bundles_passes_cleanly(self) -> None:
        self.assertEqual(sdb.check_data_bundles(root=ROOT), [])

    def test_glossary_bundle_merges_ssot_plain_text_labs_and_symbols(self) -> None:
        manifest = _load_manifest()
        gl = sdb.parse_glossary_bundle_data(manifest, root=ROOT)

        # Backward-compatible keys
        for req_key in (
            "schema",
            "cutoff_date",
            "categories",
            "counts",
            "terms",
            "symbols",
            "collisions",
            "rules_n1_n9",
            "tooltip_map",
            "bundle_sha256",
        ):
            self.assertIn(req_key, gl)

        # V2 SSOT enrichments
        expected_min_labs = site_search.min_active_labs(manifest, root=ROOT)
        self.assertIn("symbols_ssot", gl)
        self.assertIn("labs_lookup", gl)
        self.assertGreaterEqual(gl["counts"]["terms"], 151)
        self.assertGreaterEqual(gl["counts"]["symbols_ssot"], 113)
        self.assertGreaterEqual(gl["counts"]["collisions"], 16)
        self.assertEqual(gl["counts"]["rules"], 9)
        if manifest_utils.is_v3_active(manifest) or manifest_utils.is_v4_active(manifest):
            self.assertEqual(gl["counts"]["symbols"], 137)
            self.assertGreaterEqual(gl["counts"]["collisions"], 30)
            app_a = manifest_utils.chapter_by_id("appendix_a", manifest)
            app_a_sec = manifest_utils.chapter_section_prefix(app_a)
            self.assertEqual(gl["collisions"][0]["url"], f"{app_a['html']}#sec-{app_a_sec}-3")
        self.assertGreaterEqual(len(gl["labs_lookup"]), expected_min_labs)
        self.assertEqual(gl["counts"]["labs"], len(gl["labs_lookup"]))

        for lid, lab_entry in gl["labs_lookup"].items():
            self.assertEqual(lab_entry["id"], lid)
            self.assertTrue(lab_entry.get("badge"))
            self.assertTrue(lab_entry.get("title_zh"))
            self.assertTrue(lab_entry.get("title_en"))
            self.assertTrue(lab_entry.get("file"))
            self.assertIn("hasV2Audio", lab_entry)
            self.assertTrue(str(lab_entry.get("url_zh", "")).startswith("../"))
            self.assertTrue(str(lab_entry.get("url_en", "")).endswith("?lang=en"))

        # English glossary bundle also exposes zero-CJK labs_lookup and Appendix A parity
        gl_en = sdb.parse_glossary_bundle_data_en(manifest, root=ROOT)
        self.assertIn("labs_lookup", gl_en)
        self.assertEqual(len(gl_en["labs_lookup"]), len(gl["labs_lookup"]))
        self.assertEqual(gl_en["counts"]["rules"], gl["counts"]["rules"])
        self.assertEqual(gl_en["counts"]["symbols"], gl["counts"]["symbols"])
        self.assertEqual(gl_en["counts"]["collisions"], gl["counts"]["collisions"])
        if manifest_utils.is_v3_active(manifest) or manifest_utils.is_v4_active(manifest):
            app_a = manifest_utils.chapter_by_id("appendix_a", manifest)
            app_a_sec = manifest_utils.chapter_section_prefix(app_a)
            self.assertEqual(gl_en["collisions"][0]["url"], f"{app_a['html']}#sec-{app_a_sec}-3")
        self.assertIsNone(
            CJK_RE.search(json.dumps(gl_en["labs_lookup"], ensure_ascii=False)),
            "EN OMNI_GLOSSARY_DATA.labs_lookup must contain zero CJK characters",
        )

        terms_with_labs = 0
        for term in gl["terms"]:
            self.assertTrue(term.get("plain_zh"), f"{term['id']} missing plain_zh")
            self.assertTrue(term.get("plain_en"), f"{term['id']} missing plain_en")
            self.assertIsInstance(term.get("related_labs"), list)
            if term["related_labs"]:
                terms_with_labs += 1
        self.assertGreater(terms_with_labs, 50)

        capsules = gl["symbols_ssot"]["capsules"]
        self.assertGreaterEqual(len(capsules), 113)
        self.assertIn("t_c", capsules)
        self.assertTrue(capsules["t_c"]["plain_zh"])
        self.assertTrue(capsules["t_c"]["plain_en"])

    def test_ecosystem_bundle_packs_all_6_pricing_tables_and_changelog(self) -> None:
        manifest = _load_manifest()
        eco = sdb.parse_ecosystem_bundle_data(manifest, root=ROOT)

        # Backward-compatible keys
        for req_key in (
            "schema",
            "cutoff_date",
            "snapshot_date",
            "counts",
            "repo_categories",
            "license_tiers",
            "repos",
            "sota_matrices",
            "license_gotchas",
            "api_lifecycle",
            "pricing_tracks",
            "metric_rulers",
            "bundle_sha256",
        ):
            self.assertIn(req_key, eco)

        # All 6 commercial pricing tables present and non-empty
        cp = eco["commercial_pricing"]
        rt = eco["pricing_tracks"]["reference_tables"]
        expected_tables = (
            ("streaming_stt_usd_per_min", 10),
            ("streaming_tts_rates", 9),
            ("native_s2s_apis", 12),
            ("architecture_cost_comparison_usd_per_min", 5),
            ("orchestration_platforms", 3),
        )
        for tbl_key, min_rows in expected_tables:
            self.assertIn(tbl_key, cp)
            self.assertIn(tbl_key, rt)
            self.assertGreaterEqual(len(cp[tbl_key]), min_rows, f"{tbl_key} row count too small")

        self.assertIn("self_hosted_breakeven_monthly_minutes", cp)
        self.assertIn("assumed_mlops_fte_usd_per_month", cp["self_hosted_breakeven_monthly_minutes"])
        self.assertIn("reference_workload", cp)
        self.assertEqual(cp["reference_workload"].get("turns"), 10)

        # Legacy alias keys still intact
        self.assertEqual(rt["streaming_stt"], cp["streaming_stt_usd_per_min"])
        self.assertEqual(rt["streaming_tts"], cp["streaming_tts_rates"])
        self.assertEqual(rt["architecture_comparison"], cp["architecture_cost_comparison_usd_per_min"])

        # Errata changelog parsed from docs/errata-*.md
        editions = eco["changelog_errata"]
        self.assertGreaterEqual(len(editions), 2)
        dates = [e["date"] for e in editions]
        self.assertEqual(dates[0], "2026-12-25")
        self.assertIn("2026-12-15", dates)
        self.assertGreaterEqual(sum(e["item_count"] for e in editions), 50)

        # 7 evaluation metric rulers with bilingual fields
        self.assertEqual(len(eco["metric_rulers"]), 7)
        for ruler in eco["metric_rulers"]:
            self.assertTrue(ruler.get("name"))
            self.assertTrue(ruler.get("name_en"))
            self.assertTrue(ruler.get("redline_en"))

        # datasets_benchmarks & chapter_links in OMNI_ECOSYSTEM_DATA
        self.assertIn("datasets_benchmarks", eco)
        ds_bm = eco["datasets_benchmarks"]
        self.assertIsInstance(ds_bm, dict)
        for k in ("schema_version", "cutoff_date", "counts", "items"):
            self.assertIn(k, ds_bm, f"datasets_benchmarks missing key {k!r}")
        self.assertIsInstance(ds_bm["items"], list)
        self.assertEqual(eco["counts"]["datasets_benchmarks"], len(ds_bm["items"]))
        self.assertEqual(
            eco["counts"]["datasets_benchmarks_active"],
            int(ds_bm["counts"]["active_total"]),
        )
        if (ROOT / "schema" / "datasets_benchmarks_ssot.json").is_file():
            self.assertGreaterEqual(len(ds_bm["items"]), 170)
            self.assertGreaterEqual(int(ds_bm["counts"]["active_total"]), 170)

        self.assertIn("chapter_links", eco)
        ch_links = eco["chapter_links"]
        self.assertIsInstance(ch_links, dict)
        self.assertIn("by_id", ch_links)
        self.assertIn("by_topic", ch_links)
        authored_count = len(manifest_utils.authored_chapters(manifest))
        self.assertEqual(len(ch_links["by_id"]), authored_count)
        for req_topic in ("evaluation", "duplex", "serving", "agent"):
            self.assertIn(req_topic, ch_links["by_topic"], f"chapter_links.by_topic missing {req_topic!r}")
            self.assertTrue(ch_links["by_topic"][req_topic].endswith(".html"))
        if manifest_utils.is_v4_active(manifest):
            self.assertEqual(ch_links["by_topic"]["evaluation"], "49_eval-first-principles-metrics-derivations.html")
            self.assertEqual(ch_links["by_topic"]["asr"], "10_streaming-asr-core-algorithms.html")
            self.assertEqual(ch_links["by_topic"]["safety"], "32_audio-llm-safety-attacks-guardrails.html")
        elif manifest_utils.is_v3_active(manifest):
            self.assertEqual(ch_links["by_topic"]["evaluation"], "31_eval-principles-anti-shortcuts.html")

    def test_serialized_window_bundles_expose_ecosystem_and_glossary_fields(self) -> None:
        manifest = _load_manifest()
        expected_min_labs = site_search.min_active_labs(manifest, root=ROOT)
        with TemporaryDirectory() as tmp:
            assets_dir = Path(tmp) / "assets"
            sdb.build_data_bundles(assets_dir, manifest=manifest, root=ROOT, include_architectures=False)
            eco_js = assets_dir / "ecosystem_data.js"
            gl_js = assets_dir / "glossary_data.js"
            self.assertTrue(eco_js.is_file())
            self.assertTrue(gl_js.is_file())
            subprocess.run(["node", "--check", str(eco_js)], check=True)
            subprocess.run(["node", "--check", str(gl_js)], check=True)

            node_probe = r"""
            const fs = require("fs");
            const vm = require("vm");
            const ctx = { window: {} };
            vm.runInNewContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
            vm.runInNewContext(fs.readFileSync(process.argv[2], "utf8"), ctx);
            const eco = ctx.window.OMNI_ECOSYSTEM_DATA;
            const gl = ctx.window.OMNI_GLOSSARY_DATA;
            console.log(JSON.stringify({
              hasDatasetsBenchmarks: Boolean(eco && eco.datasets_benchmarks && Array.isArray(eco.datasets_benchmarks.items)),
              datasetsCount: eco && eco.datasets_benchmarks ? eco.datasets_benchmarks.items.length : 0,
              hasChapterLinks: Boolean(eco && eco.chapter_links && eco.chapter_links.by_id && eco.chapter_links.by_topic),
              chapterLinksCount: eco && eco.chapter_links ? Object.keys(eco.chapter_links.by_id).length : 0,
              hasLabsLookup: Boolean(gl && gl.labs_lookup && typeof gl.labs_lookup === "object"),
              labsLookupCount: gl && gl.labs_lookup ? Object.keys(gl.labs_lookup).length : 0
            }));
            """
            proc = subprocess.run(
                ["node", "-e", node_probe, str(eco_js), str(gl_js)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            res = json.loads(proc.stdout)
            self.assertTrue(res["hasDatasetsBenchmarks"])
            self.assertGreaterEqual(res["datasetsCount"], 170)
            self.assertTrue(res["hasChapterLinks"])
            self.assertGreaterEqual(res["chapterLinksCount"], 26)
            self.assertTrue(res["hasLabsLookup"])
            self.assertGreaterEqual(res["labsLookupCount"], expected_min_labs)


class TestV2IntelligentSearchEngine(unittest.TestCase):
    """Verify V2 search index, beginner QA integration, and Node 5-query benchmark."""

    def test_chapter_text_limit_and_python_tokenizer(self) -> None:
        self.assertEqual(site_search.CHAPTER_TEXT_LIMIT, 360)
        self.assertEqual(site_search.MIN_LABS, site_search.min_active_labs(root=ROOT))
        self.assertEqual(site_search.tokenize_query("怎么做语音Agent"), ["语音", "agent"])
        self.assertEqual(site_search.tokenize_query("CTC 为什么要有 blank"), ["ctc", "blank"])
        self.assertEqual(site_search.tokenize_query("为什么有电流声"), ["电流声"])
        self.assertEqual(site_search.tokenize_query("为什么语音模型听不出反讽"), ["语音模型听不出反讽"])
        self.assertIn("反讽", site_search.chinese_bigrams("语音模型听不出反讽"))

    def test_bilingual_search_build_verify_and_node_five_beginner_queries(self) -> None:
        manifest = _load_manifest()
        stage = manifest_utils.workflow_stage(manifest)
        expected_min_labs = site_search.min_active_labs(manifest, root=ROOT)
        self.assertEqual(site_search.MIN_LABS, expected_min_labs)

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Verify both ZH and EN search assets on temp copies of built sites
            for site_name, is_en in (("site", False), ("site_en", True)):
                if is_en and stage == "zh_rewrite":
                    continue
                src_site = ROOT / site_name
                if not src_site.is_dir():
                    self.skipTest(f"{site_name}/ not built on disk")
                tmp_site = tmp_path / site_name
                shutil.copytree(src_site, tmp_site)
                payload = site_search.build_search_assets(tmp_site, manifest, english=is_en, root=ROOT)

                self.assertGreaterEqual(payload["counts"]["qa"], 96)
                self.assertGreaterEqual(
                    payload["counts"]["lab"],
                    expected_min_labs,
                    f"{site_name} search index expected >= {expected_min_labs} lab entries, got {payload['counts']['lab']}",
                )
                arch_entries = [
                    e
                    for e in payload["entries"]
                    if str(e.get("url", "")).startswith("architectures.html#arch-")
                ]
                self.assertGreaterEqual(
                    len(arch_entries),
                    1,
                    f"{site_name} search index missing architectures.html#arch- entries",
                )
                errs = site_search.verify_search_assets(tmp_site, manifest, english=is_en, root=ROOT)
                self.assertEqual(errs, [], f"verify_search_assets({site_name}) errors: {errs}")

                client_js_path = tmp_site / "site_search.js"
                index_js_path = tmp_site / "search_index.js"
                subprocess.run(["node", "--check", str(client_js_path)], check=True)

                if is_en:
                    self.assertIsNone(CJK_RE.search(client_js_path.read_text(encoding="utf-8")))
                    self.assertIsNone(CJK_RE.search(index_js_path.read_text(encoding="utf-8")))

            # Mandatory Node benchmark on the 5 beginner queries + 6 empty-state pain-point pills
            zh_site = tmp_path / "site"
            zh_payload = site_search.load_search_index_js(zh_site / "search_index.js")
            zh_json_path = tmp_path / "zh_index.json"
            zh_json_path.write_text(json.dumps(zh_payload, ensure_ascii=False), encoding="utf-8")

            node_runner = r"""
            const fs = require("fs");
            const engine = require(process.argv[1]);
            const idx = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
            const queries = JSON.parse(process.argv[3]);
            const out = {};
            for (const q of queries) {
              const res = engine.searchIndex(idx, q, "all");
              out[q] = {
                tokens: res.tokens,
                total: res.totalForKind,
                top1: res.results[0] ? {
                  id: res.results[0].entry.id,
                  kind: res.results[0].entry.kind,
                  badge: res.results[0].entry.badge,
                  title: res.results[0].entry.title,
                  url: res.results[0].entry.url,
                  score: res.results[0].score
                } : null
              };
            }
            console.log(JSON.stringify(out));
            """
            active_ex_id = (
                "E01-01"
                if (manifest_utils.is_v3_active(manifest) or manifest_utils.is_v4_active(manifest))
                else "E00-07"
            )
            mandatory_queries = [
                "为什么语音模型听不出反讽",
                "CTC 为什么要有 blank",
                "为什么有电流声",
                "怎么做语音Agent",
                "blank",
                "听不出反讽",
                "CTC blank",
                "4-bit 电流声",
                "全双工打断",
                "每分钟多少钱",
                "商用许可红绿灯",
                active_ex_id,
                "HB-07",
                "Lab 1",
            ]
            proc = subprocess.run(
                [
                    "node",
                    "-e",
                    node_runner,
                    str(zh_site / "site_search.js"),
                    str(zh_json_path),
                    json.dumps(mandatory_queries, ensure_ascii=False),
                ],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            results = json.loads(proc.stdout)

            # 5 mandatory beginner questions: hits >= 1 AND exact Top-1 QA direct answer
            qa_ssot = json.loads((ROOT / "docs" / "beginner_qa.json").read_text(encoding="utf-8"))
            qa_href_by_id = {
                str(item["id"]): str(item["target_href_zh"])
                for item in qa_ssot.get("items", [])
                if isinstance(item, dict) and item.get("id")
            }
            expected_top1 = {
                "为什么语音模型听不出反讽": ("qa:qa-02", qa_href_by_id["qa-02"]),
                "CTC 为什么要有 blank": ("qa:qa-19", qa_href_by_id["qa-19"]),
                "为什么有电流声": ("qa:qa-54", qa_href_by_id["qa-54"]),
                "怎么做语音Agent": ("qa:qa-35", qa_href_by_id["qa-35"]),
                "blank": ("qa:qa-19", qa_href_by_id["qa-19"]),
            }
            for q, (exp_id, exp_url) in expected_top1.items():
                with self.subTest(query=q):
                    rec = results[q]
                    self.assertGreaterEqual(rec["total"], 1, f"Query {q!r} returned 0 hits")
                    self.assertIsNotNone(rec["top1"])
                    self.assertEqual(rec["top1"]["id"], exp_id, f"Query {q!r} top1 mismatch: {rec['top1']}")
                    self.assertEqual(rec["top1"]["kind"], "qa")
                    self.assertEqual(rec["top1"]["badge"], "💡 常见疑问直达")
                    self.assertEqual(rec["top1"]["url"], exp_url)

            # Verify boundary split for 怎么做语音Agent
            self.assertEqual(results["怎么做语音Agent"]["tokens"], ["语音", "agent"])

            # Verify all 6 quick pills + exact IDs hit >= 1 with accurate Top-1
            for pill in ("听不出反讽", "CTC blank", "4-bit 电流声", "全双工打断", "每分钟多少钱", "商用许可红绿灯"):
                self.assertGreaterEqual(results[pill]["total"], 1, f"Quick pill {pill!r} returned 0 hits")
            self.assertEqual(results[active_ex_id]["top1"]["id"], f"ex:{active_ex_id}")
            self.assertEqual(results["HB-07"]["top1"]["kind"], "handbook_section")
            self.assertEqual(results["Lab 1"]["top1"]["id"], "lab:lab01")


class TestV2GlossaryAndEcosystemFrontendJS(unittest.TestCase):
    """Syntax, XSS safety, and Node behavioral verification for glossary_app.js and ecosystem_app.js."""

    def test_js_syntax_and_static_security_invariants(self) -> None:
        for fname in ("glossary_app.js", "ecosystem_app.js", "architectures_app.js"):
            js_path = ROOT / "scripts" / "site_assets" / fname
            with self.subTest(file=fname):
                self.assertTrue(js_path.is_file(), f"Missing {js_path}")
                subprocess.run(["node", "--check", str(js_path)], check=True)
                raw = js_path.read_text(encoding="utf-8")
                self.assertNotIn(".innerHTML", raw, f"Unsafe .innerHTML in {fname}")
                self.assertNotIn(".outerHTML", raw, f"Unsafe .outerHTML in {fname}")
                self.assertNotIn("document.write", raw, f"Unsafe document.write in {fname}")
                self.assertIsNone(FORBIDDEN_CDN_RE.search(raw), f"CDN URL found in {fname}")
                self.assertIn("function escHtml(", raw)

    def test_glossary_app_node_behavior_bilingual_and_lab_filter(self) -> None:
        manifest = _load_manifest()
        gl_data = sdb.parse_glossary_bundle_data(manifest, root=ROOT)
        with TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "gl.json"
            data_path.write_text(json.dumps(gl_data, ensure_ascii=False), encoding="utf-8")
            script = r"""
            const fs = require("fs");
            const app = require(process.argv[1]);
            const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));

            const escaped = app.escHtml('<script>alert("x")&\'</script>');
            if (escaped.includes("<") || escaped.includes(">") || !escaped.includes("&lt;script&gt;")) {
              throw new Error("escHtml failed: " + escaped);
            }
            if (app.isSafeHref("javascript:alert(1)") || !app.isSafeHref("../assets/readme/lab/lab01_mel_rvq_codec.html")) {
              throw new Error("isSafeHref failed");
            }

            const itemsZh = app.buildGlossaryItems(data, "zh");
            const itemsEn = app.buildGlossaryItems(data, "en");
            const qRvq = app.filterAndRankGlossary(itemsZh, { cat: "all", letter: "ALL", lab: "ALL", q: "什么是 RVQ 量化" }, "zh");
            const qAlias = app.filterAndRankGlossary(itemsEn, { cat: "all", letter: "ALL", lab: "ALL", q: "what is aliasing" }, "en");
            const qLab = app.filterAndRankGlossary(itemsZh, { cat: "all", letter: "ALL", lab: "sim01", q: "" }, "zh");

            console.log(JSON.stringify({
              zhCount: itemsZh.length,
              enCount: itemsEn.length,
              rvqHits: qRvq.length,
              rvqTop: qRvq[0] ? { id: qRvq[0].id, title: qRvq[0].title, hasPlain: Boolean(qRvq[0].plain), labs: qRvq[0].relatedLabs } : null,
              enAliasHits: qAlias.length,
              enAliasTop: qAlias[0] ? { id: qAlias[0].id, title: qAlias[0].title, hasPlain: Boolean(qAlias[0].plain) } : null,
              sim01Hits: qLab.length
            }));
            """
            proc = subprocess.run(
                ["node", "-e", script, str(ROOT / "scripts" / "site_assets" / "glossary_app.js"), str(data_path)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            res = json.loads(proc.stdout)
            self.assertGreaterEqual(res["zhCount"], 200)
            self.assertGreaterEqual(res["enCount"], 200)
            self.assertGreaterEqual(res["rvqHits"], 1)
            self.assertTrue(res["rvqTop"]["hasPlain"])
            self.assertGreaterEqual(res["enAliasHits"], 1)
            self.assertTrue(res["enAliasTop"]["hasPlain"])
            self.assertGreaterEqual(res["sim01Hits"], 5)

    def test_ecosystem_app_node_behavior_6tabs_wizard_calculator_and_pricing(self) -> None:
        manifest = _load_manifest()
        eco_data = sdb.parse_ecosystem_bundle_data(manifest, root=ROOT)
        with TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "eco.json"
            data_path.write_text(json.dumps(eco_data, ensure_ascii=False), encoding="utf-8")
            script = r"""
            const fs = require("fs");
            const app = require(process.argv[1]);
            const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));

            if (app.escHtml('<img onerror=1>') !== '&lt;img onerror=1&gt;') {
              throw new Error("ecosystem escHtml failed");
            }
            const aliasCheck = {
              wizard: app.resolveTabAlias("#tab-wizard"),
              pricing: app.resolveTabAlias("#tab-pricing"),
              legacyCost: app.resolveTabAlias("#tab-cost"),
              legacyLifecycle: app.resolveTabAlias("#tab-lifecycle"),
              repos: app.resolveTabAlias("#tab-repos"),
              opsV2: app.resolveTabAlias("#tab-ops", true),
              reposV2: app.resolveTabAlias("#tab-repos", true)
            };
            const agentRecs = app.recommendStacks({
              scene: "voice_agent",
              hardware: "api_only",
              license: "strict_commercial",
              language: "zh_en"
            });
            const edgeRecs = app.recommendStacks({
              scene: "edge_offline",
              hardware: "edge_cpu_8g",
              license: "strict_commercial",
              language: "zh_en"
            });
            const calc = app.computeThreeTrackCosts(
              { turnsK: 10, turnSec: 30, cachePct: 95, videoOn: false, standbyPct: 15, monthlyMins: 300000, dualHa: true },
              data.pricing_tracks.self_hosted
            );
            const sttSample = app.formatCommercialRate(data.commercial_pricing.streaming_stt_usd_per_min[0], "stt", "zh");
            const ttsSample = app.formatCommercialRate(data.commercial_pricing.streaming_tts_rates[0], "tts", "zh");
            const s2sSample = app.formatCommercialRate(data.commercial_pricing.native_s2s_apis[0], "s2s", "en");

            console.log(JSON.stringify({
              aliasCheck,
              agentTop: agentRecs[0] ? agentRecs[0].id : null,
              edgeTop: edgeRecs[0] ? edgeRecs[0].id : null,
              calc,
              sttSample,
              ttsSample,
              s2sSample
            }));
            """
            proc = subprocess.run(
                ["node", "-e", script, str(ROOT / "scripts" / "site_assets" / "ecosystem_app.js"), str(data_path)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            res = json.loads(proc.stdout)
            self.assertEqual(res["aliasCheck"]["wizard"], "tab-wizard")
            self.assertEqual(res["aliasCheck"]["pricing"], "tab-pricing")
            self.assertEqual(res["aliasCheck"]["legacyCost"], "tab-pricing")
            self.assertEqual(res["aliasCheck"]["legacyLifecycle"], "tab-repos")
            self.assertEqual(res["aliasCheck"]["repos"], "tab-repos")
            self.assertEqual(res["aliasCheck"]["opsV2"], "tab-ops")
            self.assertEqual(res["aliasCheck"]["reposV2"], "tab-ops")
            self.assertEqual(res["agentTop"], "wz-duplex-api")
            self.assertEqual(res["edgeTop"], "wz-edge-offline")
            self.assertGreater(res["calc"]["geminiLive1NoCache"], res["calc"]["geminiLive1PerMin"])
            self.assertIn("$", res["sttSample"])
            self.assertIn("$", res["ttsSample"])
            self.assertIn("$", res["s2sSample"])


if __name__ == "__main__":
    unittest.main()
