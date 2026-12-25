"""Phase 2 high-bite regression suite for omni-language-model-tutorial.

Covers all 6 Phase 2 deliverables without modifying or weakening existing tests:
  1. TestCh00DeepExpansion
  2. TestCh01MetricAndLicenseQuickCard
  3. TestThreeTrackEntry
  4. TestTopbarNavigationAndBacklinks
  5. TestOfflineFullTextSearchAndSecurity
  6. TestEvidenceLocksUnbroken
"""

from __future__ import annotations

import inspect
import json
import re
import shutil
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
EXTERNAL_CDN_RE = re.compile(
    r"https?://(?:"
    r"cdn\.|unpkg\.com|cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com|"
    r"fonts\.googleapis\.com|fonts\.gstatic\.com|ajax\.googleapis\.com|"
    r"stackpath\.bootstrapcdn\.com|code\.jquery\.com"
    r")",
    re.IGNORECASE,
)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _extract_h2_headings(md_text: str) -> list[str]:
    """Return H2 headings outside fenced code blocks."""
    headings: list[str] = []
    in_fence = False
    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = re.match(r"^##\s+(.*?)\s*$", line)
        if match:
            headings.append(match.group(1).strip())
    return headings


def _extract_section_by_anchor(md_text: str, anchor: str) -> str:
    """Extract markdown content from <a name="anchor"></a> to next H2/H3 heading."""
    pattern = re.compile(
        rf'<a\s+(?:name|id)=["\']{re.escape(anchor)}["\']\s*>\s*</a>',
        re.IGNORECASE,
    )
    match = pattern.search(md_text)
    if not match:
        return ""
    rest = md_text[match.end() :].lstrip()
    if rest.startswith("#"):
        nl = rest.find("\n")
        rest = rest[nl + 1 :] if nl != -1 else ""
    next_heading = re.search(r"\n(?:#{2,3}\s+|<a\s+(?:name|id)=[\"']sec-)", rest)
    return rest[: next_heading.start()] if next_heading else rest


def _run_style_lint(text: str, path: Path, is_en: bool) -> tuple[list[Any], list[Any]]:
    """Run scripts.style_lint.lint_text adapting safely to its exact signature."""
    from scripts import style_lint  # type: ignore

    fn = style_lint.lint_text
    sig = inspect.signature(fn)
    pos_args: list[Any] = [text]
    if "display_path" in sig.parameters:
        pos_args.append(path.relative_to(ROOT).as_posix())
    kwargs: dict[str, Any] = {}
    if "path" in sig.parameters:
        kwargs["path"] = path
    if "lang" in sig.parameters:
        kwargs["lang"] = "en" if is_en else "zh"
    elif "english" in sig.parameters:
        kwargs["english"] = is_en
    elif "en" in sig.parameters:
        kwargs["en"] = is_en
    elif "is_en" in sig.parameters:
        kwargs["is_en"] = is_en
    if "strict" in sig.parameters:
        kwargs["strict"] = True

    result = fn(*pos_args, **kwargs)
    if hasattr(result, "hard") and hasattr(result, "soft"):
        return list(result.hard), list(result.soft)
    if hasattr(result, "hard_fails") and hasattr(result, "soft_warnings"):
        return list(result.hard_fails), list(result.soft_warnings)
    if hasattr(result, "hard_errors") and hasattr(result, "soft_warnings"):
        return list(result.hard_errors), list(result.soft_warnings)
    if hasattr(result, "errors") and hasattr(result, "warnings"):
        return list(result.errors), list(result.warnings)
    if isinstance(result, tuple) and len(result) == 2:
        return list(result[0]), list(result[1])
    if isinstance(result, dict):
        hard = result.get("errors") or result.get("hard") or result.get("hard_fails") or []
        soft = result.get("warnings") or result.get("soft") or result.get("soft_warnings") or []
        return list(hard), list(soft)
    if isinstance(result, list):
        hard = [
            item
            for item in result
            if str(getattr(item, "severity", item.get("severity", "error") if isinstance(item, dict) else "error")).lower()
            in {"error", "hard", "fail"}
        ]
        soft = [
            item
            for item in result
            if item not in hard
        ]
        return hard, soft
    raise AssertionError(f"Unexpected lint_text return type: {type(result)!r}")


def _resolve_local_target(raw_ref: str, base_file: Path, boundary_root: Path | None = None) -> Path | None:
    """Resolve a local href/src or markdown link target; return None for external/anchor-only refs."""
    ref = raw_ref.strip()
    if not ref or ref.startswith(("#", "http://", "https://", "mailto:", "tel:", "data:", "javascript:")):
        return None
    clean = unquote(ref.split("#", 1)[0].split("?", 1)[0]).strip()
    if not clean:
        return None
    if clean.startswith("/"):
        root = boundary_root or ROOT
        return (root / clean.lstrip("/")).resolve()
    return (base_file.parent / clean).resolve()


class _LinkAndLayoutParser(HTMLParser):
    """Collects topbar HTML attributes, links, sidebar-drawer count, and #main-content nesting."""

    VOID_TAGS = frozenset(
        {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, str, set[str]]] = []
        self.topbar_found = False
        self.topbar_inside_main = False
        self.sidebar_drawer_count = 0
        self.skip_link_found = False
        self.topbar_links: list[str] = []
        self.topbar_srcs: list[str] = []
        self.topbar_has_search_button = False
        self.topbar_non_switcher_text: list[str] = []
        self.page_non_switcher_text: list[str] = []
        self.all_refs: list[str] = []
        self._in_lang_switcher_depth = 0

    def _in_tag_matching(self, predicate) -> bool:
        return any(predicate(tag, el_id, classes) for tag, el_id, classes in self.stack)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        el_id = attr_map.get("id", "")
        classes = set(attr_map.get("class", "").split())

        if "href" in attr_map:
            self.all_refs.append(attr_map["href"])
        if "src" in attr_map:
            self.all_refs.append(attr_map["src"])

        if el_id == "sidebar-drawer" or "sidebar-drawer" in classes:
            self.sidebar_drawer_count += 1
        if "skip-link" in classes:
            self.skip_link_found = True

        in_main = self._in_tag_matching(lambda _t, i, _c: i == "main-content")
        is_topbar = "site-topbar" in classes
        if is_topbar:
            self.topbar_found = True
            if in_main:
                self.topbar_inside_main = True

        is_lang_link = tag == "a" and (
            "lang-switch" in classes
            or "course-lang" in classes
            or "topnav-lang" in classes
            or "zh" in attr_map.get("hreflang", "").lower()
            or "/site/" in attr_map.get("href", "")
            or attr_map.get("data-lang-switch") == "zh"
        )
        if is_lang_link:
            self._in_lang_switcher_depth += 1

        if tag not in self.VOID_TAGS:
            self.stack.append((tag, el_id, classes | ({"__lang_link__"} if is_lang_link else set())))

        in_topbar = self._in_tag_matching(lambda _t, _i, c: "site-topbar" in c)
        if in_topbar:
            if "href" in attr_map:
                self.topbar_links.append(attr_map["href"])
            if "src" in attr_map:
                self.topbar_srcs.append(attr_map["src"])
            if "data-open-omni-search" in attr_map:
                self.topbar_has_search_button = True

    def handle_endtag(self, tag: str) -> None:
        for idx in range(len(self.stack) - 1, -1, -1):
            t, _el_id, _classes = self.stack[idx]
            if t == tag:
                for _popped_t, _popped_id, popped_cls in self.stack[idx:]:
                    if "__lang_link__" in popped_cls:
                        self._in_lang_switcher_depth = max(0, self._in_lang_switcher_depth - 1)
                del self.stack[idx:]
                break

    def handle_data(self, data: str) -> None:
        if self._in_tag_matching(lambda t, _i, _c: t in {"script", "style"}):
            return
        if self._in_lang_switcher_depth == 0:
            self.page_non_switcher_text.append(data)
            if self._in_tag_matching(lambda _t, _i, c: "site-topbar" in c):
                self.topbar_non_switcher_text.append(data)


def _extract_markdown_links(md_text: str) -> list[str]:
    """Return markdown link destinations outside fenced code blocks."""
    cleaned = re.sub(r"```.*?```", "", md_text, flags=re.DOTALL)
    return re.findall(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)", cleaned)


class TestCh00DeepExpansion(unittest.TestCase):
    """Phase 2 deliverable 1: Ch00 mathematical deep expansion parity and lint cleanliness."""

    ZH_PATH = ROOT / "chapters" / "00_math-foundations.md"
    EN_PATH = ROOT / "chapters_en" / "00_math-foundations.md"

    def test_size_bounds_and_bilingual_ratio(self) -> None:
        zh_bytes = self.ZH_PATH.stat().st_size
        en_bytes = self.EN_PATH.stat().st_size
        min_bytes = 80_000
        soft_max = 235 * 1024
        hard_max = 250 * 1024

        self.assertGreaterEqual(zh_bytes, min_bytes, f"ZH Ch00 too small: {zh_bytes} bytes")
        self.assertLessEqual(zh_bytes, soft_max, f"ZH Ch00 exceeds soft cap: {zh_bytes} bytes")
        self.assertLess(zh_bytes, hard_max)

        self.assertGreaterEqual(en_bytes, min_bytes, f"EN Ch00 too small: {en_bytes} bytes")
        self.assertLessEqual(en_bytes, soft_max, f"EN Ch00 exceeds soft cap: {en_bytes} bytes")
        self.assertLess(en_bytes, hard_max)

        ratio = zh_bytes / en_bytes
        self.assertGreaterEqual(ratio, 0.75, f"ZH/EN byte ratio too low: {ratio:.3f}")
        self.assertLessEqual(ratio, 1.30, f"ZH/EN byte ratio too high: {ratio:.3f}")

    def test_h2_headings_match_bilingual_readings(self) -> None:
        readings = json.loads(_read_text(ROOT / "reports" / "bilingual_readings.json"))
        zh_h2 = _extract_h2_headings(_read_text(self.ZH_PATH))
        en_h2 = _extract_h2_headings(_read_text(self.EN_PATH))

        self.assertEqual(len(zh_h2), 3, f"Expected 3 H2 titles in ZH Ch00, got: {zh_h2}")
        self.assertEqual(len(en_h2), 3, f"Expected 3 H2 titles in EN Ch00, got: {en_h2}")

        # Locate Ch00 record regardless of dict/list schema
        ch00_entry: Any = None
        if isinstance(readings, dict):
            ch00_entry = (
                readings.get("00_math-foundations.md")
                or readings.get("chapters/00_math-foundations.md")
                or readings.get("00")
                or (readings.get("sections") or {}).get("chapters/00_math-foundations.md")
            )
            if ch00_entry is None and isinstance(readings.get("chapters"), (dict, list)):
                items = readings["chapters"].values() if isinstance(readings["chapters"], dict) else readings["chapters"]
                for item in items:
                    if isinstance(item, dict) and "00_math-foundations" in json.dumps(item, ensure_ascii=False):
                        ch00_entry = item
                        break
        elif isinstance(readings, list):
            for item in readings:
                if isinstance(item, dict) and "00_math-foundations" in json.dumps(item, ensure_ascii=False):
                    ch00_entry = item
                    break

        self.assertIsNotNone(ch00_entry, "Ch00 entry missing from reports/bilingual_readings.json")
        serialized = json.dumps(ch00_entry, ensure_ascii=False)
        for title in zh_h2:
            self.assertIn(title, serialized, f"ZH H2 title not in bilingual_readings.json: {title}")
        for title in en_h2:
            self.assertIn(title, serialized, f"EN H2 title not in bilingual_readings.json: {title}")

    def test_required_anchors_exercises_figures_and_wavs(self) -> None:
        zh = _read_text(self.ZH_PATH)
        en = _read_text(self.EN_PATH)

        required_anchors = [
            "sec-0-1", "sec-0-1-1", "sec-0-1-2", "sec-0-1-3", "sec-0-1-4",
            "sec-0-2", "sec-0-2-1", "sec-0-2-2", "sec-0-2-3", "sec-0-2-4", "sec-0-2-5",
            "sec-0-3", "sec-0-3-1", "sec-0-3-2",
        ]
        for anchor in required_anchors:
            pat = re.compile(rf'(?:name|id)=["\']{re.escape(anchor)}["\']')
            self.assertRegex(zh, pat, f"Missing #{anchor} in ZH Ch00")
            self.assertRegex(en, pat, f"Missing #{anchor} in EN Ch00")

        expected_tags = [f"0-{i}" for i in range(1, 13)]
        zh_tags = re.findall(r"\\tag\{([^}]+)\}", zh)
        en_tags = re.findall(r"\\tag\{([^}]+)\}", en)
        self.assertEqual(zh_tags, expected_tags, f"ZH Ch00 equation tags mismatch: {zh_tags}")
        self.assertEqual(en_tags, expected_tags, f"EN Ch00 equation tags mismatch: {en_tags}")

        for idx in range(1, 9):
            ex_pat = re.compile(rf"\be00-0{idx}\b", re.IGNORECASE)
            self.assertRegex(zh, ex_pat, f"Missing exercise e00-0{idx} in ZH Ch00")
            self.assertRegex(en, ex_pat, f"Missing exercise e00-0{idx} in EN Ch00")

        zh_fig_re = re.compile(r"\.\./figures/([A-Za-z0-9_.-]+\.png)")
        en_fig_re = re.compile(r"\.\./figures_en/([A-Za-z0-9_.-]+\.png)")
        wav_re = re.compile(r"\.\./codes/chapters/ch00/audio/([A-Za-z0-9_.-]+\.wav)")

        zh_figs = sorted(set(zh_fig_re.findall(zh)))
        en_figs = sorted(set(en_fig_re.findall(en)))
        self.assertEqual(len(zh_figs), 8, f"Expected 8 figures in ZH Ch00, found {len(zh_figs)}: {zh_figs}")
        self.assertEqual(zh_figs, en_figs, "ZH and EN Ch00 figure sets differ")

        zh_wavs = sorted(set(wav_re.findall(zh)))
        en_wavs = sorted(set(wav_re.findall(en)))
        self.assertEqual(len(zh_wavs), 4, f"Expected 4 WAVs in ZH Ch00, found {len(zh_wavs)}: {zh_wavs}")
        self.assertEqual(zh_wavs, en_wavs, "ZH and EN Ch00 WAV sets differ")

    def test_mandatory_phase2_concepts_and_numerical_anchors(self) -> None:
        for label, path in [("ZH", self.ZH_PATH), ("EN", self.EN_PATH)]:
            text = _read_text(path)
            with self.subTest(lang=label):
                # Uniform quantization definite integral & binary MiB/hr storage ledger
                self.assertRegex(text, r"\\Delta_\{(?:\\mathrm\{pcm\}|pcm)\}\^2\s*/\s*12|Δ[^.\n]{0,12}/12")
                self.assertIn("6.0206", text)
                self.assertIn("1.7609", text)
                self.assertIn("164.79", text)

                # Gibbs phenomenon & Gibbs' inequality
                self.assertRegex(text, r"8\.95\s*\\?%|0\.0895")
                self.assertRegex(text, r"\bsinc\b", re.IGNORECASE)
                self.assertRegex(text, r"\\ln\s*u\s*\\le\s*u\s*-\s*1|ln\s*u\s*(?:<=|≤)\s*u\s*-\s*1")

                # 10-layer Mimi 25 Hz SEANet receptive field
                self.assertRegex(text, r"4(?:,|\{,\})?280")
                self.assertIn("178.33", text)
                self.assertRegex(text, r"1(?:,|\{,\})?920")

                # 2x2 causal attention hand trace, KV cache reuse, MHA/GQA/MQA ledger
                self.assertRegex(text, r"KV[\s-]*Cache", re.IGNORECASE)
                for term in ("MHA", "GQA", "MQA", "GiB", "MiB"):
                    self.assertIn(term, text)

                # Relocated §0.2.6 -> Ch13 §13.1 MDP, off-policy importance sampling, clipping, ddof=0
                self.assertIn("13_audio-reinforcement-learning.md#sec-13-1", text)
                ch13_path = path.parent / "13_audio-reinforcement-learning.md"
                ch13_txt = _read_text(ch13_path)
                sec131 = "\n".join(
                    _extract_section_by_anchor(ch13_txt, a)
                    for a in ("sec-13-1", "sec-13-1-1", "sec-13-1-2", "sec-13-1-3")
                )
                self.assertTrue(sec131, f"Ch13 §13.1 body empty in {label}")
                self.assertRegex(sec131, r"\\pi_\\theta|\\pi_\{\\theta\}")
                self.assertRegex(sec131, r"\\pi_\{\\mathrm\{old\}\}|\\pi_\{old\}")
                self.assertRegex(sec131, r"clip", re.IGNORECASE)
                self.assertIn("ddof=0", sec131)

    def test_style_lint_zero_hard_and_zero_soft(self) -> None:
        for is_en, path in [(False, self.ZH_PATH), (True, self.EN_PATH)]:
            hard, soft = _run_style_lint(_read_text(path), path, is_en=is_en)
            self.assertEqual(hard, [], f"{path.name} (en={is_en}) hard lint fails: {hard}")
            self.assertEqual(soft, [], f"{path.name} (en={is_en}) soft lint warnings: {soft}")


class TestCh01MetricAndLicenseQuickCard(unittest.TestCase):
    """Phase 2 deliverable 2: Ch01 §1.4.5 metric & 4-layer license quick card."""

    ZH_PATH = ROOT / "chapters" / "01_problem-definition.md"
    EN_PATH = ROOT / "chapters_en" / "01_problem-definition.md"
    REQUIRED_METRICS = ("WER", "CER", "MER", "RTF", "RTFx", "MOS", "CMOS", "UTMOS", "SIM-o", "SIM-r")

    def test_sec_1_4_5_metrics_licenses_and_crosslinks(self) -> None:
        for label, path in [("ZH", self.ZH_PATH), ("EN", self.EN_PATH)]:
            text = _read_text(path)
            with self.subTest(lang=label):
                self.assertIn('<a name="sec-1-4-5"></a>', text)
                sec = _extract_section_by_anchor(text, "sec-1-4-5")
                self.assertTrue(sec, f"§1.4.5 empty in {label}")

                for metric in self.REQUIRED_METRICS:
                    if metric == "MOS":
                        self.assertRegex(sec, r"(?<![A-Za-z])MOS(?![A-Za-z])", f"Missing standalone MOS in {label} §1.4.5")
                    else:
                        self.assertIn(metric, sec, f"Missing metric {metric} in {label} §1.4.5")

                for gate in ("L1", "L2", "L3", "L4"):
                    self.assertRegex(sec, rf"\b{gate}\b", f"Missing license gate {gate} in {label} §1.4.5")

                # Four-layer weakest-link formula & L01-L29 ledger handoff
                self.assertIn(r"R_{\mathrm{sys}}", sec, f"Missing weakest-link risk formula in {label} §1.4.5")
                self.assertIn("L01–L29", sec, f"Missing L01–L29 ledger reference in {label} §1.4.5")

                # Streamlined §1.4.5 delegates detailed 11-metric table & 268-repo license traps
                # to standalone glossary/ecosystem dashboards, Ch15, Ch11, and HB-06.
                for target_link in (
                    "glossary.html",
                    "ecosystem.html",
                    "15_evaluation-benchmarks-selection.md#sec-15-2",
                    "15_evaluation-benchmarks-selection.md#sec-15-5",
                    "11_data-engineering-and-multimodal-pretraining.md#sec-11-2",
                    "06_benchmarks_errata_and_licenses.md",
                ):
                    self.assertIn(target_link, sec, f"Missing cross-link {target_link} in {label} §1.4.5")

                # Verify delegated advanced metrics remain intact in their authoritative chapters
                ch15_text = _read_text(path.parent / "15_evaluation-benchmarks-selection.md")
                for adv_metric in ("PESQ", "STOI", "FAD"):
                    self.assertIn(adv_metric, ch15_text, f"Delegated metric {adv_metric} missing in {label} Ch15")
                ch13_text = _read_text(path.parent / "13_audio-reinforcement-learning.md")
                self.assertIn("FCDR", ch13_text, f"Delegated metric FCDR missing in {label} Ch13")

    def test_style_lint_zero_hard_fails(self) -> None:
        for is_en, path in [(False, self.ZH_PATH), (True, self.EN_PATH)]:
            hard, _soft = _run_style_lint(_read_text(path), path, is_en=is_en)
            self.assertEqual(hard, [], f"{path.name} (en={is_en}) hard lint fails: {hard}")


class TestThreeTrackEntry(unittest.TestCase):
    """Phase 2 deliverable 3: Three-Track Entry across README, course home, and intro cards."""

    TARGET_FILES = (
        ROOT / "README.md",
        ROOT / "README_EN.md",
        ROOT / "scripts" / "course_home" / "index.html",
        ROOT / "scripts" / "course_home_en" / "index.html",
        ROOT / "assets" / "readme" / "course-intro.html",
        ROOT / "assets" / "readme" / "course-intro-en.html",
    )

    def test_three_track_entry_and_track_compatibility(self) -> None:
        for path in self.TARGET_FILES:
            text = _read_text(path)
            with self.subTest(file=str(path.relative_to(ROOT))):
                plain_text = re.sub(r"<[^>]+>", "", text)
                self.assertNotRegex(plain_text, r"09\s*(?:→|->)\s*11\s*(?:→|->)\s*10\s*(?:→|->)\s*12", "Stale 09 -> 11 -> 10 -> 12 jump banner present")
                self.assertRegex(plain_text, r"09[^\n]{0,60}10", "Missing monotonic 09 -> 10 Voice Agent spine")
                self.assertRegex(text, r"HB-00.{0,12}HB-07|HB-00.*HB-07", "Missing HB-00..HB-07 reference")
                self.assertRegex(text, r"速览|全景|Quick|Panorama", re.IGNORECASE)
                self.assertRegex(text, r"前沿|Frontier", re.IGNORECASE)
                for track in ("Track A", "Track B", "Track C", "Track D"):
                    self.assertIn(track, text, f"Missing compatibility label {track}")

    def test_no_broken_local_links(self) -> None:
        for path in self.TARGET_FILES:
            text = _read_text(path)
            refs = (
                _extract_markdown_links(text)
                if path.suffix == ".md"
                else re.findall(r'(?:href|src)=["\']([^"\']+)["\']', text)
            )
            broken: list[str] = []
            base_for_links = (ROOT / "site" / "index.html") if "course_home/" in path.as_posix() else ((ROOT / "site_en" / "index.html") if "course_home_en/" in path.as_posix() else path)
            for ref in refs:
                target = _resolve_local_target(ref, base_for_links, boundary_root=ROOT)
                if target is None:
                    continue
                if not target.exists():
                    broken.append(ref)
            self.assertEqual(broken, [], f"Broken local links in {path.relative_to(ROOT)}: {broken}")


class TestTopbarNavigationAndBacklinks(unittest.TestCase):
    """Phase 2 deliverable 4: Built-site topbar nav, responsive CSS, and 25/25 chapter backlinks."""

    STANDALONE_SITE_PAGES = ("glossary.html", "ecosystem.html")

    def _check_site_pages(self, site_dir: Path, is_en: bool) -> None:
        from scripts.build_site import LEGACY_HTML_REDIRECTS
        from scripts.manifest_utils import authored_chapters, authored_research, load_manifest
        manifest = load_manifest()
        expected_pages = (
            len(authored_chapters(manifest))
            + len(authored_research(manifest))
            + len(self.STANDALONE_SITE_PAGES)
        )
        self.assertIn(len(authored_chapters(manifest)), (25, 26))
        self.assertEqual(expected_pages, 36, f"Expected 36 built pages (26 chapters + 8 handbooks + 2 dashboards), got {expected_pages}")
        for standalone in self.STANDALONE_SITE_PAGES:
            self.assertTrue((site_dir / standalone).is_file(), f"Missing standalone page {site_dir.name}/{standalone}")
        pages = sorted(p for p in site_dir.rglob("*.html") if not (p.parent == site_dir and p.name in LEGACY_HTML_REDIRECTS))
        self.assertEqual(len(pages), expected_pages, f"Expected {expected_pages} built HTML pages in {site_dir.name}, found {len(pages)}")

        for page in pages:
            parser = _LinkAndLayoutParser()
            parser.feed(_read_text(page))
            rel = page.relative_to(ROOT)

            with self.subTest(page=str(rel)):
                self.assertTrue(parser.topbar_found, f"Missing .site-topbar in {rel}")
                self.assertFalse(parser.topbar_inside_main, f".site-topbar nested inside #main-content in {rel}")
                self.assertTrue(parser.skip_link_found, f"Missing .skip-link in {rel}")
                self.assertEqual(
                    parser.sidebar_drawer_count,
                    1,
                    f"Expected exactly 1 sidebar-drawer in {rel}, got {parser.sidebar_drawer_count}",
                )
                self.assertTrue(parser.topbar_has_search_button, f"Missing [data-open-omni-search] in {rel}")

                joined_hrefs = "\n".join(parser.topbar_links)
                in_res = page.parent.name == "research"
                self.assertIn("index.html" if in_res else "research/index.html", parser.topbar_links, f"Topbar missing HB-00 link in {rel}")
                for hb in range(1, 8):
                    self.assertRegex(
                        joined_hrefs,
                        rf"(?:0{hb}_|HB-0{hb}|hb-0{hb})",
                        f"Topbar missing handbook HB-0{hb} link in {rel}",
                    )
                for lab in range(1, 7):
                    self.assertRegex(
                        joined_hrefs,
                        rf"lab0{lab}",
                        f"Topbar missing browser lab0{lab} link in {rel}",
                    )

                for ref in parser.topbar_links + parser.topbar_srcs:
                    target = _resolve_local_target(ref, page, boundary_root=site_dir)
                    if target is not None:
                        self.assertTrue(target.exists(), f"Broken topbar ref '{ref}' in {rel} -> {target}")

                if is_en:
                    topbar_text = "".join(parser.topbar_non_switcher_text)
                    self.assertFalse(
                        CJK_RE.search(topbar_text),
                        f"Unexpected CJK in EN topbar of {rel}: {topbar_text!r}",
                    )
                    if page.name == "index.html" and page.parent == site_dir:
                        page_text = "".join(parser.page_non_switcher_text)
                        self.assertFalse(
                            CJK_RE.search(page_text),
                            f"Unexpected CJK in EN landing page {rel}",
                        )

    def test_zh_and_en_site_topbars(self) -> None:
        self._check_site_pages(ROOT / "site", is_en=False)
        self._check_site_pages(ROOT / "site_en", is_en=True)

    def test_site_css_mobile_and_print_rules(self) -> None:
        from scripts import build_site  # type: ignore

        css = str(getattr(build_site, "SITE_CSS", ""))
        self.assertTrue(css, "build_site.SITE_CSS is empty")
        self.assertRegex(css, r"@media\s*\(\s*max-width\s*:\s*920px\s*\)")
        self.assertIn(".topnav-menu", css)
        self.assertRegex(css, r"max-width\s*:\s*calc\(\s*100vw\s*-\s*24px\s*\)|100vw")
        self.assertRegex(css, r"@media\s+print[\s\S]*?\.site-topbar[\s\S]*?display\s*:\s*none")

    def test_all_25_chapters_have_symmetric_handbook_and_lab_backlinks(self) -> None:
        zh_dir = ROOT / "chapters"
        en_dir = ROOT / "chapters_en"
        from scripts.manifest_utils import authored_chapters, load_manifest
        manifest_files = sorted(ch["file"] for ch in authored_chapters(load_manifest()))
        self.assertIn(len(manifest_files), (25, 26))
        zh_chapters = sorted(p for p in zh_dir.glob("*.md"))
        en_chapters = sorted(p for p in en_dir.glob("*.md"))

        self.assertEqual([p.name for p in zh_chapters], manifest_files)
        self.assertEqual([p.name for p in en_chapters], manifest_files)

        hb_re = re.compile(r"(?:research_en|research)/[A-Za-z0-9_.-]+\.md$")
        lab_re = re.compile(r"assets/readme/lab/(?:lab0[1-6]|sim\d{2})_[A-Za-z0-9_.-]+\.html$")

        for zh_p, en_p in zip(zh_chapters, en_chapters):
            self.assertEqual(zh_p.name, en_p.name)
            zh_links = _extract_markdown_links(_read_text(zh_p))
            en_links = _extract_markdown_links(_read_text(en_p))

            zh_hbs: set[str] = set()
            en_hbs: set[str] = set()
            zh_labs: set[str] = set()
            en_labs: set[str] = set()

            for raw_ref in zh_links:
                if raw_ref.startswith(("http://", "https://")):
                    continue
                clean_path = raw_ref.split("#", 1)[0].split("?", 1)[0]
                hb_m = hb_re.search(clean_path)
                lab_m = lab_re.search(clean_path)
                if hb_m:
                    target = _resolve_local_target(raw_ref, zh_p, boundary_root=ROOT)
                    self.assertTrue(target is not None and target.is_file(), f"Broken ZH HB backlink {raw_ref} in {zh_p.name}")
                    zh_hbs.add(hb_m.group(0).replace("research_en/", "research/"))
                if lab_m:
                    target = _resolve_local_target(raw_ref, zh_p, boundary_root=ROOT)
                    self.assertTrue(target is not None and target.is_file(), f"Broken ZH Lab backlink {raw_ref} in {zh_p.name}")
                    zh_labs.add(lab_m.group(0))

            for raw_ref in en_links:
                if raw_ref.startswith(("http://", "https://")):
                    continue
                clean_path = raw_ref.split("#", 1)[0].split("?", 1)[0]
                hb_m = hb_re.search(clean_path)
                lab_m = lab_re.search(clean_path)
                if hb_m:
                    target = _resolve_local_target(raw_ref, en_p, boundary_root=ROOT)
                    self.assertTrue(target is not None and target.is_file(), f"Broken EN HB backlink {raw_ref} in {en_p.name}")
                    en_hbs.add(hb_m.group(0).replace("research_en/", "research/"))
                if lab_m:
                    target = _resolve_local_target(raw_ref, en_p, boundary_root=ROOT)
                    self.assertTrue(target is not None and target.is_file(), f"Broken EN Lab backlink {raw_ref} in {en_p.name}")
                    en_labs.add(lab_m.group(0))

            with self.subTest(chapter=zh_p.name):
                self.assertTrue(zh_hbs, f"ZH {zh_p.name} missing Markdown handbook backlink")
                self.assertTrue(zh_labs, f"ZH {zh_p.name} missing Markdown browser lab backlink")
                self.assertEqual(zh_hbs, en_hbs, f"Handbook backlink mismatch in {zh_p.name}: {zh_hbs} vs {en_hbs}")
                self.assertEqual(zh_labs, en_labs, f"Lab backlink mismatch in {zh_p.name}: {zh_labs} vs {en_labs}")


class TestOfflineFullTextSearchAndSecurity(unittest.TestCase):
    """Phase 2 deliverable 5: Offline search index coverage, digest, CJK hygiene, and XSS/mutation defense."""

    TOPICAL_QUERIES = ("Gibbs", "SEANet", "GQA", "FCDR", "E00-07", "HB-07", "COLA")

    def _verify_search(self, site_dir: Path, is_en: bool) -> dict[str, Any]:
        from scripts import site_search  # type: ignore

        verify_fn = site_search.verify_search_assets
        sig = inspect.signature(verify_fn)
        kwargs: dict[str, Any] = {}
        if "is_en" in sig.parameters:
            kwargs["is_en"] = is_en
        elif "lang" in sig.parameters:
            kwargs["lang"] = "en" if is_en else "zh"

        errors = verify_fn(site_dir, **kwargs)
        self.assertEqual(errors, [], f"verify_search_assets errors for {site_dir.name}: {errors}")

        index_data = site_search.load_search_index_js(site_dir / "search_index.js")
        self.assertIsInstance(index_data, dict)
        return index_data

    def _get_expected_digest(self, is_en: bool) -> str:
        if is_en:
            from scripts import build_site_en  # type: ignore

            manifest = json.loads(_read_text(ROOT / "scripts" / "book_manifest.json"))
            return str(build_site_en.site_en_source_digest(manifest))
        from scripts import build_site  # type: ignore

        manifest = json.loads(_read_text(ROOT / "scripts" / "book_manifest.json"))
        return str(build_site.site_source_digest(manifest))

    def test_search_assets_digest_coverage_and_queries(self) -> None:
        for site_name, is_en in (("site", False), ("site_en", True)):
            site_dir = ROOT / site_name
            with self.subTest(site=site_name):
                index_data = self._verify_search(site_dir, is_en=is_en)
                expected_digest = self._get_expected_digest(is_en=is_en)
                self.assertEqual(index_data.get("site_digest"), expected_digest, "Stale site_digest in search_index.js")

                entries = index_data.get("entries") or index_data.get("items") or index_data.get("docs") or []
                self.assertTrue(isinstance(entries, list) and len(entries) > 0, "Empty search index entries")

                serialized_entries = [json.dumps(e, ensure_ascii=False) for e in entries]
                chapters = {
                    e.get("doc_id") or e.get("url", "").split("#")[0]
                    for e in entries
                    if str(e.get("type", e.get("kind", ""))).lower() in {"chapter", "section", "chapter_section"}
                    or "chapters" in str(e.get("url", ""))
                }
                handbooks = {
                    e.get("doc_id") or e.get("url", "").split("#")[0]
                    for e in entries
                    if str(e.get("type", e.get("kind", ""))).lower() in {"handbook", "research", "handbook_section"}
                    or "research" in str(e.get("url", ""))
                    or re.search(r"\bHB-0[0-7]\b", json.dumps(e, ensure_ascii=False))
                }
                glossary_count = sum(
                    1
                    for e in entries
                    if str(e.get("type", e.get("kind", ""))).lower() == "glossary"
                    or "glossary" in str(e.get("url", "")).lower()
                )
                exercise_ids = {
                    m.upper()
                    for blob in serialized_entries
                    for m in re.findall(r"\bE\d{2}[a-z]?-\d{2}\b", blob, re.IGNORECASE)
                }
                lab_ids = {
                    m.lower()
                    for blob in serialized_entries
                    for m in re.findall(r"\blab0[1-6]\b", blob, re.IGNORECASE)
                }

                self.assertGreaterEqual(len(chapters), 25, f"Expected >=25 chapters, got {len(chapters)}")
                self.assertGreaterEqual(len(handbooks), 8, f"Expected >=8 handbooks, got {len(handbooks)}")
                self.assertGreaterEqual(glossary_count, 151, f"Expected >=151 glossary terms, got {glossary_count}")
                self.assertGreaterEqual(len(exercise_ids), 338, f"Expected >=338 exercises, got {len(exercise_ids)}")
                self.assertEqual(len(lab_ids), 6, f"Expected 6 browser labs, got {lab_ids}")

                joined_lower = "\n".join(serialized_entries).lower()
                for q in self.TOPICAL_QUERIES:
                    self.assertIn(q.lower(), joined_lower, f"Query '{q}' missing from {site_name}/search_index.js")

                search_js = _read_text(site_dir / "site_search.js")
                index_js = _read_text(site_dir / "search_index.js")

                if is_en:
                    self.assertFalse(CJK_RE.search(search_js), "site_en/site_search.js contains CJK characters")
                    self.assertFalse(CJK_RE.search(index_js), "site_en/search_index.js contains CJK characters")

                for asset_name, content in (("site_search.js", search_js), ("search_index.js", index_js)):
                    self.assertIsNone(
                        EXTERNAL_CDN_RE.search(content),
                        f"External CDN URL detected in {site_name}/{asset_name}",
                    )
                    self.assertNotIn("</script", content.lower(), f"Unescaped </script in {site_name}/{asset_name}")

                # Enforce safe DOM construction (no dynamic innerHTML assignment)
                self.assertIsNone(
                    re.search(r"\.innerHTML\s*\+?=", search_js),
                    f"Unsafe .innerHTML assignment found in {site_name}/site_search.js",
                )

    def test_adversarial_xss_escaping_and_mutation_rejection(self) -> None:
        from scripts import site_search  # type: ignore

        payload = {
            "title": "</script><script>alert(1)</script><img src=x onerror=alert(1)>\u2028\u2029",
            "url": "javascript:alert(1)",
            "snippet": "</SCRIPT><svg onload=alert(1)>\u2028",
        }
        serializer = getattr(site_search, "serialize_search_index_js", None) or getattr(
            site_search, "dumps_search_index_js", None
        )
        self.assertIsNotNone(serializer, "site_search must expose serialize_search_index_js or dumps_search_index_js")
        serialized = str(serializer(payload))
        self.assertIn("\\u003c", serialized.lower(), "Serializer must escape '<' to '\\u003c'")
        self.assertNotIn("</script", serialized.lower(), "Raw </script leaked into serialized search index")
        self.assertNotIn("\u2028", serialized, "Raw U+2028 line separator leaked into serialized search index")
        self.assertNotIn("\u2029", serialized, "Raw U+2029 paragraph separator leaked into serialized search index")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_site = Path(tmp) / "site"
            shutil.copytree(ROOT / "site", tmp_site)
            idx_path = tmp_site / "search_index.js"
            original = _read_text(idx_path)

            # Mutation 1: Inject javascript: URL
            mutated_js_url = re.sub(
                r'"url"\s*:\s*"[^"]+"',
                '"url":"javascript:alert(1)"',
                original,
                count=1,
            )
            self.assertNotEqual(mutated_js_url, original, "Failed to mutate a URL field for negative test")
            idx_path.write_text(mutated_js_url, encoding="utf-8")
            errs_url = site_search.verify_search_assets(tmp_site)
            self.assertTrue(errs_url, "verify_search_assets MUST reject a javascript: URL mutation")

            # Mutation 2: Corrupt site_digest
            mutated_digest = re.sub(
                r'"site_digest"\s*:\s*"[^"]+"',
                '"site_digest":"0000000000000000deadbeef"',
                original,
                count=1,
            )
            self.assertNotEqual(mutated_digest, original, "Failed to mutate site_digest for negative test")
            idx_path.write_text(mutated_digest, encoding="utf-8")
            errs_digest = site_search.verify_search_assets(tmp_site)
            self.assertTrue(errs_digest, "verify_search_assets MUST reject a stale site_digest mutation")


class TestEvidenceLocksUnbroken(unittest.TestCase):
    """Phase 2 deliverable 6: All evidence line locks (>=1050) remain intact."""

    def test_relocate_evidence_lines_check(self) -> None:
        from scripts import relocate_evidence_lines  # type: ignore

        result = relocate_evidence_lines.relocate_workspace(ROOT, mode="check")
        if isinstance(result, dict):
            self.assertEqual(result.get("status"), "ok", f"Evidence lock check failed: {result}")
            self.assertEqual(result.get("errors"), [], f"Evidence lock errors: {result.get('errors')}")
            lock_count = result.get("total_locks") or result.get("locks") or result.get("checked") or 0
        else:
            self.assertEqual(list(getattr(result, "errors", [])), [], f"Evidence lock errors: {result}")
            lock_count = int(getattr(result, "unchanged_count", 0)) + int(getattr(result, "relocated_count", 0))
        self.assertGreaterEqual(lock_count, 1050, f"Expected >=1050 locks checked, got {lock_count}")


if __name__ == "__main__":
    unittest.main()
