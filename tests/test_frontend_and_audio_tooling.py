"""Fast, offline, cross-platform unit tests for core frontend, server, SVG, and audio scripts.

Covers six previously untested tooling modules using in-memory inputs and ``TemporaryDirectory``
fixtures only (zero network sockets, zero Chrome/Node subprocesses):
  1. ``scripts/serve_site.py``
  2. ``scripts/site_data_bundle.py``
  3. ``scripts/site_shell.py``
  4. ``scripts/build_audio_peaks.py``
  5. ``scripts/apply_real_voice_fade.py``
  6. ``scripts/make_svgs_en.py``
"""
from __future__ import annotations

import contextlib
from hashlib import sha256
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
import wave
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import apply_real_voice_fade as arvf
from scripts import build_audio_peaks as bap
from scripts import make_svgs_en as mse
from scripts import serve_site
from scripts import site_data_bundle as sdb
from scripts import site_shell
from scripts.manifest_utils import load_manifest


def _make_bare_range_handler(
    root: Path,
    request_path: str = "/site/index.html",
    headers: dict[str, str] | None = None,
    *,
    root_redirect: str = "/site/index.html",
    allow_dir_listing: bool = False,
) -> tuple[serve_site.SiteRangeRequestHandler, list[tuple[int, dict[str, str]]], list[tuple[int, str]]]:
    """Instantiate SiteRangeRequestHandler without opening any network socket."""
    handler = object.__new__(serve_site.SiteRangeRequestHandler)
    handler._serve_root = root.resolve()
    handler._allow_dir_listing = allow_dir_listing
    handler._root_redirect = root_redirect
    handler._byte_range = None
    handler.directory = str(root.resolve())
    handler.path = request_path
    handler.headers = headers or {}
    handler.wfile = io.BytesIO()

    responses: list[tuple[int, dict[str, str]]] = []
    errors: list[tuple[int, str]] = []
    current_headers: dict[str, str] = {}

    def _send_response(code: int, message: str | None = None) -> None:
        nonlocal current_headers
        current_headers = {}
        responses.append((int(code), current_headers))

    def _send_header(key: str, value: str) -> None:
        current_headers[key] = value

    def _end_headers() -> None:
        pass

    def _send_error(code: int, message: str | None = None, explain: str | None = None) -> None:
        errors.append((int(code), str(message or "")))

    handler.send_response = _send_response  # type: ignore[assignment]
    handler.send_header = _send_header  # type: ignore[assignment]
    handler.end_headers = _end_headers  # type: ignore[assignment]
    handler.send_error = _send_error  # type: ignore[assignment]
    return handler, responses, errors


def _write_wav(path: Path, raw_frames: bytes, *, nchannels: int, sampwidth: int, framerate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(nchannels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(framerate)
        wf.writeframes(raw_frames)


def _build_pcm16_wav_with_list_info(
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
    info_fields: dict[str, str] | None = None,
) -> tuple[bytes, bytes]:
    """Construct a mono 16-bit PCM RIFF/WAVE payload with an appended LIST/INFO chunk."""
    pcm_bytes = np.asarray(samples, dtype="<i2").tobytes()
    fmt_body = struct.pack("<HHIIHH", 1, 1, sample_rate, sample_rate * 2, 2, 16)
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    data_chunk = b"data" + struct.pack("<I", len(pcm_bytes)) + pcm_bytes
    if len(pcm_bytes) % 2 == 1:
        data_chunk += b"\x00"

    info_parts = [b"INFO"]
    for tag, value in (info_fields or {"INAM": "Unit Clip", "IART": "Public Domain"}).items():
        encoded = value.encode("utf-8") + b"\x00"
        pad = b"\x00" if len(encoded) % 2 == 1 else b""
        info_parts.append(tag.encode("ascii") + struct.pack("<I", len(encoded)) + encoded + pad)
    list_body = b"".join(info_parts)
    list_chunk = b"LIST" + struct.pack("<I", len(list_body)) + list_body

    riff_body = b"WAVE" + fmt_chunk + data_chunk + list_chunk
    wav_bytes = b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body
    return wav_bytes, list_chunk


class _TopbarInspector(HTMLParser):
    """Lightweight DOM inspector for verifying rendered topbar structure & ARIA semantics."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, dict[str, str]]] = []
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.top_links_children: list[tuple[str, dict[str, str]]] = []
        self.menus: dict[str, list[tuple[str, dict[str, str], str]]] = {}
        self.active_menu: str | None = None
        self.current_menu_child: tuple[str, dict[str, str], list[str]] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        self.tags.append((tag, attr_map))

        if self.stack and self.stack[-1][0] == "div" and "topnav-links" in self.stack[-1][1].get("class", "").split():
            self.top_links_children.append((tag, attr_map))

        if tag == "details" and attr_map.get("data-topnav-menu"):
            self.active_menu = attr_map["data-topnav-menu"]
            self.menus.setdefault(self.active_menu, [])

        if (
            self.active_menu is not None
            and self.stack
            and self.stack[-1][0] == "div"
            and self.stack[-1][1].get("role") == "menu"
        ):
            self.current_menu_child = (tag, attr_map, [])

        self.stack.append((tag, attr_map))

    def handle_data(self, data: str) -> None:
        if self.current_menu_child is not None:
            self.current_menu_child[2].append(data)

    def handle_endtag(self, tag: str) -> None:
        if self.current_menu_child is not None and self.current_menu_child[0] == tag:
            ctag, cattrs, parts = self.current_menu_child
            if self.active_menu is not None:
                self.menus[self.active_menu].append((ctag, cattrs, "".join(parts).strip()))
            self.current_menu_child = None
        if self.stack:
            popped_tag, popped_attrs = self.stack.pop()
            if popped_tag == "details" and popped_attrs.get("data-topnav-menu") == self.active_menu:
                self.active_menu = None


class TestServeSite(unittest.TestCase):
    """Unit tests for scripts/serve_site.py byte-range parsing and path security."""

    def test_parse_byte_range_valid_closed_open_and_suffix(self) -> None:
        self.assertEqual(serve_site.parse_byte_range("bytes=0-9", 100), (0, 9))
        self.assertEqual(serve_site.parse_byte_range("bytes=50-500", 100), (50, 99))
        self.assertEqual(serve_site.parse_byte_range("BYTES= 10 - 19 ", 100), (10, 19))
        self.assertEqual(serve_site.parse_byte_range("bytes=0-0", 1), (0, 0))
        self.assertEqual(serve_site.parse_byte_range("bytes=25-", 100), (25, 99))
        self.assertEqual(serve_site.parse_byte_range("bytes=0-", 100), (0, 99))
        self.assertEqual(serve_site.parse_byte_range("bytes=-20", 100), (80, 99))
        self.assertEqual(serve_site.parse_byte_range("bytes=-500", 100), (0, 99))

    def test_parse_byte_range_malformed_returns_none(self) -> None:
        malformed = [
            None,
            "",
            "items=0-9",
            "bytes=",
            "bytes=-",
            "bytes=0-4,5-9",
            "bytes=20-10",
            "bytes=0-1-2",
            "bytes=abc-def",
            "bytes=-abc",
            "bytes=０-５",
        ]
        for header in malformed:
            with self.subTest(header=header):
                self.assertIsNone(serve_site.parse_byte_range(header, 100))  # type: ignore[arg-type]

    def test_parse_byte_range_unsatisfiable_raises(self) -> None:
        unsatisfiable = [
            ("bytes=100-", 100),
            ("bytes=100-150", 100),
            ("bytes=-0", 100),
            ("bytes=0-0", 0),
            ("bytes=0-", 0),
            ("bytes=-10", 0),
        ]
        for header, size in unsatisfiable:
            with self.subTest(header=header, size=size):
                with self.assertRaises(serve_site.UnsatisfiableRangeError):
                    serve_site.parse_byte_range(header, size)

    def test_translate_path_allows_valid_and_blocks_traversal_nul_and_hidden(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            index_file = root / "site" / "index.html"
            index_file.parent.mkdir(parents=True)
            index_file.write_text("<h1>ok</h1>", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
            (root / ".dsh-meow").write_text("secret", encoding="utf-8")

            handler, _, _ = _make_bare_range_handler(root)

            resolved = Path(handler.translate_path("/site/index.html?lang=en#top")).resolve()
            self.assertEqual(resolved, index_file)

            for bad_nul in ("/site/index.html%00.png", "/site/a\x00b"):
                with self.subTest(path=bad_nul):
                    with self.assertRaises(serve_site._InvalidPathError):
                        handler.translate_path(bad_nul)

            forbidden_paths = (
                "/../etc/passwd",
                "/site/../../secret.txt",
                "/%2e%2e/secret.txt",
                "/%252e%252e/secret.txt",
                "/site/%252e%252e/%252e%252e/secret.txt",
                r"\site\index.html",
                "/%5csecret.txt",
                "/.git/config",
                "/.dsh-meow",
                "/site/.hidden",
            )
            for bad_path in forbidden_paths:
                with self.subTest(path=bad_path):
                    with self.assertRaises(serve_site._PathTraversalError):
                        handler.translate_path(bad_path)

    def test_send_head_enforces_400_403_206_and_416_in_memory(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            payload = b"0123456789"
            wav_file = root / "assets" / "clip.wav"
            wav_file.parent.mkdir(parents=True)
            wav_file.write_bytes(payload)

            h_nul, _, err_nul = _make_bare_range_handler(root, "/assets/clip%00.wav")
            self.assertIsNone(h_nul.send_head())
            self.assertEqual(err_nul[0][0], 400)

            for blocked in ("/.git/config", "/.dsh-meow", "/%252e%252e/clip.wav"):
                h_forb, _, err_forb = _make_bare_range_handler(root, blocked)
                self.assertIsNone(h_forb.send_head())
                self.assertEqual(err_forb[0][0], 403, f"Expected 403 for {blocked}")

            h_206, resp_206, err_206 = _make_bare_range_handler(
                root, "/assets/clip.wav", headers={"Range": "bytes=2-5"}
            )
            fp = h_206.send_head()
            self.assertIsNotNone(fp)
            try:
                h_206._stream_file(fp)  # type: ignore[arg-type]
            finally:
                fp.close()  # type: ignore[union-attr]
            self.assertEqual(err_206, [])
            self.assertEqual(resp_206[0][0], 206)
            self.assertEqual(resp_206[0][1]["Content-Range"], "bytes 2-5/10")
            self.assertEqual(resp_206[0][1]["Content-Length"], "4")
            self.assertEqual(resp_206[0][1]["Content-Type"], "audio/wav")
            self.assertEqual(h_206.wfile.getvalue(), b"2345")

            h_416, resp_416, _ = _make_bare_range_handler(
                root, "/assets/clip.wav", headers={"Range": "bytes=50-"}
            )
            self.assertIsNone(h_416.send_head())
            self.assertEqual(resp_416[0][0], 416)
            self.assertEqual(resp_416[0][1]["Content-Range"], "bytes */10")


class TestSiteDataBundle(unittest.TestCase):
    """Unit tests for scripts/site_data_bundle.py text cleaning, escaping, and bundle contracts."""

    def test_strip_md_preserves_code_wildcards_and_cleans_formatting(self) -> None:
        raw = "**Bold** &amp; *italic* [Link Text](https://example.com) with `studio/*` and `[4]*8`."
        self.assertEqual(sdb._strip_md(raw), "Bold & italic Link Text with studio/* and [4]*8.")
        self.assertEqual(sdb._strip_md("  multi   **nested**   space \n"), "multi nested space")
        nested = sdb._strip_md_deep({"a": "**x**", "b": ["`y*z`", 42, True]})
        self.assertEqual(nested, {"a": "x", "b": ["y*z", 42, True]})

    def test_tex_to_readable_plain_converts_math_to_clean_unicode(self) -> None:
        self.assertEqual(sdb._tex_to_readable_plain(r"$f_s \in \mathbb{R}$"), "f_s ∈ ℝ")
        self.assertEqual(sdb._tex_to_readable_plain(r"$\alpha + \beta \le \Delta$"), "α + β ≤ Δ")
        self.assertEqual(sdb._tex_to_readable_plain(r"$\mathbf{h}_t \cdot \sqrt{d}$"), "h_t·√(d)")
        self.assertEqual(sdb._tex_to_readable_plain(r"$\hat{y} + \bar{x} + \log n$"), "y\u0302 + x\u0304 + log n")
        self.assertEqual(sdb._tex_to_readable_plain(r"$2^{3} \to 8$ and $\{1,\dots,Q\}$"), "2³ → 8 and {1,…,Q}")
        self.assertEqual(sdb._tex_to_readable_plain("Plain   text\twithout TeX"), "Plain text without TeX")

    def test_serialize_window_bundle_escapes_script_breakouts_and_roundtrips(self) -> None:
        payload = {
            "xss": "</script><script>alert(1)</script>",
            "amp": "A & B > C < D",
            "line_sep": "x\u2028y\u2029z",
            "count": 3,
        }
        js = sdb.serialize_window_bundle("OMNI_TEST_DATA", payload, comment="Unit test bundle")
        self.assertTrue(js.startswith("/* Unit test bundle"))
        self.assertIn("window.OMNI_TEST_DATA = ", js)
        self.assertNotIn("</script", js.lower())
        self.assertNotIn("<", js)
        self.assertNotIn(">", js)
        self.assertNotIn("&", js)
        self.assertNotIn("\u2028", js)
        self.assertNotIn("\u2029", js)

        json_part = js.split("window.OMNI_TEST_DATA = ", 1)[1].rstrip(";\n")
        self.assertEqual(json.loads(json_part), payload)

        self.assertTrue(sdb._is_safe_url(""))
        self.assertTrue(sdb._is_safe_url("https://example.org/doc"))
        self.assertTrue(sdb._is_safe_url("glossary.html#gl-001"))
        for bad_url in ("javascript:alert(1)", "  DATA:text/html,hi", "VbScript:msgbox(1)"):
            self.assertFalse(sdb._is_safe_url(bad_url))

    def test_build_and_validate_data_bundles_structure_in_tempdir(self) -> None:
        self.assertEqual(sdb.check_data_bundles(root=ROOT), [])
        manifest = load_manifest()
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "assets"
            built = sdb.build_data_bundles(out_dir, manifest=manifest, root=ROOT, include_architectures=True)

            self.assertEqual(set(built.keys()), {"glossary", "ecosystem", "labs", "architectures"})
            gl = built["glossary"]
            eco = built["ecosystem"]
            labs = built["labs"]
            arch = built["architectures"]

            for key, payload in built.items():
                self.assertEqual(payload["schema"], sdb.SCHEMA_VERSION, f"{key} schema version mismatch")
                self.assertRegex(payload["cutoff_date"], r"^\d{4}-\d{2}-\d{2}$")
                self.assertRegex(payload["bundle_sha256"], r"^[0-9a-f]{64}$")

            self.assertGreaterEqual(gl["counts"]["terms"], 151)
            self.assertGreaterEqual(gl["counts"]["symbols"], 40)
            self.assertGreaterEqual(gl["counts"]["collisions"], 16)
            self.assertGreaterEqual(len(gl["tooltip_map"]), 150)

            self.assertGreaterEqual(eco["counts"]["repos"], 260)
            self.assertGreaterEqual(eco["counts"]["sota_matrices"], 7)
            self.assertGreaterEqual(eco["counts"]["license_gotchas"], 25)

            self.assertEqual(labs["count"], 17)
            self.assertEqual(len(labs["labs"]), 17)

            self.assertGreaterEqual(arch["counts"]["exhibits"], 1)
            self.assertEqual(len(arch["exhibits"]), arch["counts"]["exhibits"])

            for fname, var_name in (
                ("glossary_data.js", "OMNI_GLOSSARY_DATA"),
                ("ecosystem_data.js", "OMNI_ECOSYSTEM_DATA"),
                ("labs_data.js", "OMNI_LABS_DATA"),
                ("architectures_data.js", "OMNI_ARCHITECTURES_DATA"),
            ):
                content = (out_dir / fname).read_text(encoding="utf-8")
                self.assertIn(f"window.{var_name} = ", content)
                self.assertNotIn("</script", content.lower())


class TestSiteShell(unittest.TestCase):
    """Unit tests for scripts/site_shell.py prefix normalization, topbar semantics, and asset copy."""

    def test_norm_prefix_cross_platform(self) -> None:
        self.assertEqual(site_shell._norm_prefix(""), "")
        self.assertEqual(site_shell._norm_prefix("."), "")
        self.assertEqual(site_shell._norm_prefix("./"), "")
        self.assertEqual(site_shell._norm_prefix(".."), "../")
        self.assertEqual(site_shell._norm_prefix("../"), "../")
        self.assertEqual(site_shell._norm_prefix("./research"), "research/")
        self.assertEqual(site_shell._norm_prefix(r"sub\dir"), "sub/dir/")

    def test_render_topbar_zh_and_en_entries_menus_and_semantics(self) -> None:
        import re

        manifest = load_manifest()
        expected_labels = {
            "zh": ("首页", "课程大纲", "实验室", "生态选型", "术语问答"),
            "en": ("Home", "Syllabus", "Labs", "Ecosystem", "Glossary"),
        }
        expected_hrefs = ("index.html", "00_overview.html", "labs.html", "ecosystem.html", "glossary.html")

        for lang in ("zh", "en"):
            with self.subTest(lang=lang):
                html_out = site_shell.render_topbar(
                    active_tab="glossary",
                    lang=lang,
                    rel_prefix="",
                    manifest=manifest,
                    current_html="glossary.html",
                )
                inspector = _TopbarInspector()
                inspector.feed(html_out)
                inspector.close()

                # Top-level semantic landmark
                tag_names = [t for t, _ in inspector.tags]
                self.assertIn("header", tag_names)
                self.assertIn("nav", tag_names)

                # v2.0 flat top-bar: exactly 5 direct <a> links, zero nested dropdown walls
                self.assertEqual(len(inspector.top_links_children), 5)
                self.assertEqual([t for t, _ in inspector.top_links_children], ["a", "a", "a", "a", "a"])
                self.assertEqual([a.get("href") for _, a in inspector.top_links_children], list(expected_hrefs))
                for lbl in expected_labels[lang]:
                    self.assertIn(lbl, html_out)
                self.assertEqual(inspector.menus, {})

                # Right-side GitHub repository link is present with safe external attributes
                self.assertIn('class="topnav-github"', html_out)
                self.assertIn(f'href="{site_shell.GITHUB_REPO_URL}"', html_out)
                self.assertIn('target="_blank"', html_out)
                self.assertIn('rel="noopener noreferrer"', html_out)

                # Active tab marker on Glossary
                glossary_tag, glossary_attrs = inspector.top_links_children[4]
                self.assertEqual(glossary_tag, "a")
                self.assertIn("is-active", glossary_attrs.get("class", "").split())
                self.assertEqual(glossary_attrs.get("aria-current"), "page")

                # EN topbar has zero CJK outside the explicit language-switcher link
                if lang == "en":
                    without_lang_link = re.sub(r'<a class="topnav-lang"[^>]*>.*?</a>', "", html_out)
                    self.assertIsNone(mse.CJK_RE.search(without_lang_link))

        # Inside research/ subdirectory, topbar links resolve cleanly via ../ prefix without double research/
        nested_html = site_shell.render_topbar(
            active_tab="handbooks",
            lang="zh",
            rel_prefix="../",
            manifest=manifest,
            current_html="05_exercises_audio_and_labs.html",
        )
        self.assertIn('href="../index.html"', nested_html)
        self.assertIn('href="../labs.html"', nested_html)
        self.assertNotIn("research/research/", nested_html)

        # Standalone architectures.html preserves the 5-link topbar and routes lang toggle cleanly
        for lang, expected_counterpart in (
            ("zh", "../site_en/architectures.html"),
            ("en", "../site/architectures.html"),
        ):
            arch_bar = site_shell.render_topbar(
                active_tab="architectures",
                lang=lang,
                rel_prefix="",
                manifest=manifest,
                current_html="architectures.html",
            )
            arch_inspector = _TopbarInspector()
            arch_inspector.feed(arch_bar)
            arch_inspector.close()
            self.assertEqual(len(arch_inspector.top_links_children), 5)
            self.assertIn(f'href="{expected_counterpart}"', arch_bar)

    def test_copy_site_assets_head_links_and_page_tools_bar(self) -> None:
        with TemporaryDirectory() as tmp:
            site_dir = Path(tmp) / "site_out"
            written = site_shell.copy_site_assets(site_dir, rel_prefix="../")
            self.assertEqual([p.name for p in written], list(site_shell.SITE_ASSET_FILES))
            for dst in written:
                self.assertTrue(dst.is_file())
                src = site_shell.SITE_ASSETS_SRC / dst.name
                self.assertEqual(dst.read_bytes(), src.read_bytes())

        head_html = site_shell.site_head_links("../")
        self.assertIn('content="../"', head_html)
        self.assertIn('href="../assets/site.css"', head_html)
        body_html = site_shell.site_body_scripts("../", include_glossary_data=False, include_search=False)
        self.assertIn('src="../assets/highlight.js"', body_html)
        self.assertIn('src="../assets/site.js"', body_html)
        self.assertNotIn("glossary_data.js", body_html)
        self.assertNotIn("site_search.js", body_html)

        tools_zh = site_shell.render_page_tools_bar("zh")
        tools_en = site_shell.render_page_tools_bar("en")
        self.assertIn('role="status"', tools_zh)
        self.assertIn("展开本页推导", tools_zh)
        self.assertIn('role="status"', tools_en)
        self.assertIn("Expand derivations", tools_en)
        self.assertIsNone(mse.CJK_RE.search(tools_en))

    def test_stage_pages_topbar_and_root_portal_github_links_and_box_sizing(self) -> None:
        import re
        from scripts import stage_pages

        repo_url = site_shell.GITHUB_REPO_URL
        anchor_re = re.compile(
            r'<a\b[^>]*href="' + re.escape(repo_url) + r'"[^>]*>',
            re.IGNORECASE,
        )
        for name, html_snippet in (
            ("GUIDE_TOPBAR_HTML", stage_pages.GUIDE_TOPBAR_HTML),
            ("GUIDE_TOPBAR_HTML_EN", stage_pages.GUIDE_TOPBAR_HTML_EN),
            ("ROOT_INDEX_HTML", stage_pages.ROOT_INDEX_HTML),
        ):
            with self.subTest(constant=name):
                self.assertIn(repo_url, html_snippet)
                m = anchor_re.search(html_snippet)
                self.assertIsNotNone(m, f"{name} missing <a> linking to {repo_url}")
                tag = m.group(0)
                self.assertIn('target="_blank"', tag)
                self.assertIn('rel="noopener noreferrer"', tag)

        # Mobile overflow guard in root landing portal
        self.assertRegex(
            stage_pages.ROOT_INDEX_HTML,
            r"box-sizing\s*:\s*border-box",
            "ROOT_INDEX_HTML must include box-sizing:border-box to prevent mobile overflow",
        )

    def test_course_home_and_portable_intro_contain_github_repo_links(self) -> None:
        import re

        repo_url = site_shell.GITHUB_REPO_URL
        anchor_re = re.compile(
            r'<a\b[^>]*href="' + re.escape(repo_url) + r'"[^>]*>',
            re.IGNORECASE,
        )
        targets = (
            ROOT / "scripts" / "course_home" / "index.html",
            ROOT / "scripts" / "course_home_en" / "index.html",
            ROOT / "assets" / "readme" / "course-intro.html",
            ROOT / "assets" / "readme" / "course-intro-en.html",
        )
        for path in targets:
            with self.subTest(path=path.relative_to(ROOT).as_posix()):
                self.assertTrue(path.is_file(), f"Missing course home artifact: {path}")
                content = path.read_text(encoding="utf-8")
                matches = anchor_re.findall(content)
                self.assertTrue(matches, f"{path.relative_to(ROOT)} missing GitHub repository link")
                self.assertTrue(
                    any('target="_blank"' in tag and 'rel="noopener noreferrer"' in tag for tag in matches),
                    f"{path.relative_to(ROOT)} GitHub link missing target=_blank rel=noopener noreferrer",
                )

    def test_built_sites_all_non_redirect_pages_include_topnav_github_link(self) -> None:
        from scripts import build_site

        self.assertTrue((site_shell.SITE_ASSETS_SRC / "architectures_app.js").is_file())
        repo_url = site_shell.GITHUB_REPO_URL
        for site_name in ("site", "site_en"):
            site_dir = ROOT / site_name
            self.assertTrue((site_dir / "architectures.html").is_file(), f"Missing {site_name}/architectures.html")
            self.assertTrue(
                (site_dir / "assets" / "architectures_app.js").is_file(),
                f"Missing {site_name}/assets/architectures_app.js",
            )
            self.assertTrue(
                (site_dir / "assets" / "architectures_data.js").is_file(),
                f"Missing {site_name}/assets/architectures_data.js",
            )
            checked = 0
            for html_file in sorted(site_dir.rglob("*.html")):
                rel = html_file.relative_to(site_dir).as_posix()
                if rel in build_site.LEGACY_HTML_REDIRECTS:
                    continue
                checked += 1
                raw = html_file.read_text(encoding="utf-8")
                with self.subTest(page=f"{site_name}/{rel}"):
                    self.assertIn('class="topnav-github"', raw)
                    self.assertIn(f'href="{repo_url}"', raw)
            self.assertGreaterEqual(checked, 62, f"Unexpectedly few non-redirect pages in {site_name}/")


class TestBuildAudioPeaks(unittest.TestCase):
    """Unit tests for scripts/build_audio_peaks.py across PCM widths, stereo, silence, and size limits."""

    def test_extract_wav_peaks_8bit_16bit_24bit_stereo_and_silence(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1. 8-bit unsigned mono (centered at 128): first half +/-64, second half silence (128)
            wav8 = base / "mono8.wav"
            raw8 = bytes([192, 64] * 160 + [128] * 320)
            _write_wav(wav8, raw8, nchannels=1, sampwidth=1, framerate=8000)
            res8 = bap.extract_wav_peaks(wav8, num_bins=16)
            self.assertEqual(res8["sample_rate"], 8000)
            self.assertEqual(res8["channels"], 1)
            self.assertEqual(len(res8["peaks"]), 16)
            self.assertEqual(res8["peaks"][:8], [100] * 8)
            self.assertEqual(res8["peaks"][8:], [0] * 8)

            # 2. 16-bit signed mono staircase: Q1=8000 (50%), Q2=16000 (100%), Q3-Q4=0 (0%)
            wav16 = base / "mono16.wav"
            samples16 = [8000] * 160 + [-16000] * 160 + [0] * 320
            raw16 = struct.pack(f"<{len(samples16)}h", *samples16)
            _write_wav(wav16, raw16, nchannels=1, sampwidth=2, framerate=16000)
            res16 = bap.extract_wav_peaks(wav16, num_bins=16)
            peaks16 = res16["peaks"]
            self.assertEqual(len(peaks16), 16)
            self.assertEqual(peaks16[:4], [50] * 4)
            self.assertEqual(peaks16[4:8], [100] * 4)
            self.assertEqual(peaks16[8:], [0] * 8)
            for p in peaks16:
                self.assertIsInstance(p, int)
                self.assertGreaterEqual(p, 0)
                self.assertLessEqual(p, 100)
                self.assertGreaterEqual(p / 100.0, 0.0)
                self.assertLessEqual(p / 100.0, 1.0)

            # 3. 16-bit stereo: left channel silent, right channel carries peak
            wav_stereo = base / "stereo16.wav"
            stereo_frames = []
            for i in range(320):
                stereo_frames.extend((0, 12000 if i < 160 else 0))
            _write_wav(wav_stereo, struct.pack(f"<{len(stereo_frames)}h", *stereo_frames), nchannels=2, sampwidth=2, framerate=16000)
            res_st = bap.extract_wav_peaks(wav_stereo, num_bins=8)
            self.assertEqual(res_st["channels"], 2)
            self.assertEqual(res_st["peaks"], [100, 100, 100, 100, 0, 0, 0, 0])

            # 4. 24-bit signed mono
            wav24 = base / "mono24.wav"
            hi_sample = (400000).to_bytes(3, "little", signed=True)
            zero24 = (0).to_bytes(3, "little", signed=True)
            _write_wav(wav24, hi_sample * 80 + zero24 * 80, nchannels=1, sampwidth=3, framerate=16000)
            res24 = bap.extract_wav_peaks(wav24, num_bins=4)
            self.assertEqual(res24["peaks"], [100, 100, 0, 0])

            # 5. Pure silence (16-bit zeros and 8-bit 128s) + 0-frame empty WAV
            for name, raw_s, sw in (
                ("silent16.wav", b"\x00\x00" * 320, 2),
                ("silent8.wav", bytes([128] * 320), 1),
                ("empty16.wav", b"", 2),
            ):
                p = base / name
                _write_wav(p, raw_s, nchannels=1, sampwidth=sw, framerate=16000)
                r = bap.extract_wav_peaks(p, num_bins=12)
                self.assertEqual(r["peaks"], [0] * 12)

            with self.assertRaises(ValueError):
                bap.extract_wav_peaks(wav16, num_bins=0)

    def test_build_payload_cli_check_and_size_ceiling(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            tone = struct.pack("<320h", *([10000] * 160 + [-5000] * 160))
            _write_wav(root / "assets" / "audio" / "a.wav", tone, nchannels=1, sampwidth=2, framerate=16000)
            _write_wav(root / "codes" / "demo" / "b.wav", tone, nchannels=1, sampwidth=2, framerate=16000)
            # Outside SCAN_DIRS ("codes", "assets"): must be ignored
            _write_wav(root / "other" / "ignored.wav", tone, nchannels=1, sampwidth=2, framerate=16000)

            out_json = root / "assets" / "audio" / "audio_peaks.json"
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc_write = bap.main(["--root", str(root), "--output", str(out_json), "--bins", "32"])
            self.assertEqual(rc_write, 0)
            self.assertTrue(out_json.is_file())
            self.assertLess(out_json.stat().st_size, bap.MAX_OUTPUT_BYTES)

            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["count"], 2)
            self.assertEqual(loaded["num_bins"], 32)
            self.assertEqual(sorted(loaded["files"].keys()), ["assets/audio/a.wav", "codes/demo/b.wav"])

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc_check_ok = bap.main(["--root", str(root), "--output", str(out_json), "--bins", "32", "--check"])
            self.assertEqual(rc_check_ok, 0)

            # Mutated JSON fails --check
            out_json.write_text("{}\n", encoding="utf-8")
            stale_err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stale_err):
                rc_check_stale = bap.main(["--root", str(root), "--output", str(out_json), "--bins", "32", "--check"])
            self.assertEqual(rc_check_stale, 1)
            self.assertIn("out of date", stale_err.getvalue())

            # Enforcing MAX_OUTPUT_BYTES ceiling fails with exit 1
            over_err = io.StringIO()
            with mock.patch.object(bap, "MAX_OUTPUT_BYTES", 16):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(over_err):
                    rc_over = bap.main(["--root", str(root), "--output", str(out_json), "--bins", "32"])
            self.assertEqual(rc_over, 1)
            self.assertIn("limit", over_err.getvalue())


class TestApplyRealVoiceFade(unittest.TestCase):
    """Unit tests for scripts/apply_real_voice_fade.py endpoint fading and LIST/INFO preservation."""

    def test_apply_fade_zeros_endpoints_and_preserves_list_info_byte_for_byte(self) -> None:
        samples = np.full(1600, 20000, dtype="<i2")
        samples[-1] = -20000
        raw, list_chunk = _build_pcm16_wav_with_list_info(
            samples,
            sample_rate=16000,
            info_fields={"INAM": "Test Voice", "IART": "Speaker A", "ICMT": "Public Domain Mark 1.0"},
        )

        faded_raw, info = arvf.apply_fade_to_wav_bytes(raw, fade_ms=15.0)
        self.assertEqual(info["rate"], 16000)
        self.assertEqual(info["n_fade"], 240)
        self.assertEqual(info["orig_last"], -20000)
        self.assertEqual(info["new_last"], 0)
        self.assertEqual(len(faded_raw), len(raw))

        # Header before data payload and trailing LIST/INFO chunk remain byte-for-byte identical
        rate, data_off, data_sz = arvf._locate_data_chunk(faded_raw)
        self.assertEqual(rate, 16000)
        self.assertEqual(faded_raw[:data_off], raw[:data_off])
        self.assertEqual(faded_raw[data_off + data_sz :], raw[data_off + data_sz :])
        self.assertEqual(faded_raw[data_off + data_sz :], list_chunk)

        pcm = np.frombuffer(faded_raw[data_off : data_off + data_sz], dtype="<i2")
        self.assertEqual(int(pcm[0]), 0)
        self.assertEqual(int(pcm[-1]), 0)
        # Interior samples untouched; fade-in increases monotonically and fade-out decreases monotonically
        self.assertEqual(int(pcm[400]), 20000)
        self.assertTrue(np.all(np.diff(pcm[:240]) >= 0))
        self.assertGreater(int(pcm[120]), 9000)
        self.assertLess(int(pcm[120]), 11000)
        self.assertTrue(np.all(np.diff(np.abs(pcm[-240:])) <= 0))

    def test_apply_fade_skips_fade_in_when_head_already_zero_and_validates_errors(self) -> None:
        samples = np.full(1600, 15000, dtype="<i2")
        samples[0] = 0
        raw, _ = _build_pcm16_wav_with_list_info(samples, sample_rate=16000)

        faded_raw, _ = arvf.apply_fade_to_wav_bytes(raw, fade_ms=15.0)
        _, data_off, data_sz = arvf._locate_data_chunk(faded_raw)
        pcm = np.frombuffer(faded_raw[data_off : data_off + data_sz], dtype="<i2")
        self.assertEqual(int(pcm[0]), 0)
        self.assertEqual(int(pcm[1]), 15000)
        self.assertEqual(int(pcm[-1]), 0)

        # Too short clip raises ValueError
        short_raw, _ = _build_pcm16_wav_with_list_info(np.full(100, 5000, dtype="<i2"), sample_rate=16000)
        with self.assertRaises(ValueError):
            arvf.apply_fade_to_wav_bytes(short_raw, fade_ms=15.0)

        # Invalid RIFF header raises ValueError
        with self.assertRaises(ValueError):
            arvf.apply_fade_to_wav_bytes(b"NOT_A_WAV_FILE")

    def test_process_real_voice_roundtrip_in_tempdir(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            rv_dir = root / "assets" / "audio" / "real_voice"
            rv_dir.mkdir(parents=True)

            raw, list_chunk = _build_pcm16_wav_with_list_info(
                np.full(1600, 12000, dtype="<i2"), sample_rate=16000
            )
            clip_path = rv_dir / "rv_test.wav"
            clip_path.write_bytes(raw)
            manifest_path = rv_dir / "MANIFEST.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "clips": [
                            {
                                "file": "rv_test.wav",
                                "sha256": sha256(raw).hexdigest(),
                                "bytes": len(raw),
                            }
                        ]
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            # Before fade: --check fails due to non-zero head/tail
            fail_err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(fail_err):
                self.assertEqual(arvf.process_real_voice(root, write=False), 1)
            self.assertIn("head=12000", fail_err.getvalue())
            # Apply fade & sync manifest
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(arvf.process_real_voice(root, write=True), 0)
            # Re-check passes and LIST/INFO remains intact
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(arvf.process_real_voice(root, write=False), 0)
            updated_bytes = clip_path.read_bytes()
            self.assertTrue(updated_bytes.endswith(list_chunk))
            updated_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(updated_manifest["clips"][0]["sha256"], sha256(updated_bytes).hexdigest())


class TestMakeSvgsEn(unittest.TestCase):
    """Unit tests for scripts/make_svgs_en.py pure translation helpers, XML validity, and 0-CJK guard."""

    def test_pure_translation_and_typography_helpers(self) -> None:
        self.assertEqual(mse._join_tspan_lines(["全双工", "语音模型"]), "全双工语音模型")
        self.assertEqual(mse._join_tspan_lines(["Audio", "Tokenizer"]), "Audio Tokenizer")
        self.assertEqual(mse._replace_font_family("'PingFang SC', sans-serif"), mse.FONT_SANS_EN)
        self.assertEqual(mse._replace_font_family("'Songti SC', serif"), mse.FONT_SERIF_EN)
        self.assertEqual(mse._replace_font_family("'JetBrains Mono', monospace"), "'JetBrains Mono', monospace")

        exact = {"声学编码器": "Acoustic Encoder", "通用标题": "Generic Title"}
        overrides = {"demo.svg": {"通用标题": "Custom SVG Title"}}
        self.assertEqual(mse._translate_lookup("通用标题", "demo.svg", exact, overrides), "Custom SVG Title")
        self.assertEqual(mse._translate_lookup("通用标题", "other.svg", exact, overrides), "Generic Title")
        self.assertEqual(mse._translate_lookup(" 声学编码器 ", "demo.svg", exact, overrides), "Acoustic Encoder")
        self.assertIsNone(mse._translate_lookup("未收录词条", "demo.svg", exact, overrides))

        wrapped = mse._wrap_english_lines("Streaming audio language model architecture", 120.0, 12.0)
        self.assertGreaterEqual(len(wrapped), 2)
        self.assertEqual(" ".join(wrapped), "Streaming audio language model architecture")

    def test_translate_svg_file_preserves_xml_and_yields_zero_cjk(self) -> None:
        sample_svg = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 220" width="600" height="220" aria-label="音频流处理示意图">
  <title>音频流处理示意图</title>
  <desc>展示编码器与解码器的数据流</desc>
  <rect x="20" y="50" width="160" height="60" rx="8" fill="#eef4ff" stroke="#1e3a8a"/>
  <text x="100" y="84" text-anchor="middle" font-family="PingFang SC, sans-serif" font-size="14">声学编码器</text>
  <rect x="220" y="50" width="220" height="80" rx="8" fill="#f8fafc" stroke="#334155"/>
  <text x="235" y="78" font-family="PingFang SC, sans-serif" font-size="12"><tspan x="235" dy="0">第一行说明</tspan><tspan x="235" dy="18">第二行补充</tspan></text>
  <text x="480" y="84" font-family="JetBrains Mono, monospace" font-size="12">16 kHz</text>
</svg>
"""
        exact = {
            "音频流处理示意图": "Audio Stream Processing Diagram",
            "展示编码器与解码器的数据流": "Shows data flow between encoder and decoder",
            "声学编码器": "Acoustic Encoder",
            "第一行说明第二行补充": "First line explanation with second line details for wrapping",
        }
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "sample_diagram.svg"
            src.write_text(sample_svg, encoding="utf-8")
            missing: list[tuple[str, str]] = []
            out_xml = mse.translate_svg_file(src, exact, {}, {}, missing)

        self.assertEqual(missing, [])
        self.assertEqual(mse.validate_svg_xml("sample_diagram.svg", out_xml), [])
        self.assertIsNone(mse.FORBIDDEN_RE.search(out_xml))

        root = ET.fromstring(out_xml.encode("utf-8"))
        self.assertEqual(root.attrib["aria-label"], "Audio Stream Processing Diagram")
        all_text = " ".join(t.strip() for t in root.itertext() if t and t.strip())
        self.assertIn("Acoustic Encoder", all_text)
        self.assertIn("16 kHz", all_text)
        self.assertIn("First line explanation", all_text)
        self.assertNotIn("PingFang SC", out_xml)
        self.assertIn("JetBrains Mono", out_xml)

    def test_translate_svg_records_missing_and_validator_catches_cjk_and_broken_xml(self) -> None:
        untranslated_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 80">'
            '<text x="10" y="40" font-size="12">缺失译文节点</text>'
            "</svg>"
        )
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "missing.svg"
            src.write_text(untranslated_svg, encoding="utf-8")
            missing: list[tuple[str, str]] = []
            out_xml = mse.translate_svg_file(src, {}, {}, {}, missing)

        self.assertEqual(missing, [("missing.svg", "缺失译文节点")])
        errs_cjk = mse.validate_svg_xml("missing.svg", out_xml)
        self.assertTrue(any("forbidden CJK" in e for e in errs_cjk))

        errs_quote = mse.validate_svg_xml(
            "quote.svg",
            '<svg xmlns="http://www.w3.org/2000/svg"><text>\u201cSmart quote\u201d</text></svg>',
        )
        self.assertTrue(any("forbidden CJK" in e for e in errs_quote))

        errs_xml = mse.validate_svg_xml("broken.svg", "<svg><text>unclosed</svg>")
        self.assertTrue(any("XML ParseError" in e for e in errs_xml))


if __name__ == "__main__":
    unittest.main()
