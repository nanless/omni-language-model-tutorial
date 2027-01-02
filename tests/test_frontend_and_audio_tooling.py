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
import copy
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
from scripts.manifest_utils import (
    authored_labs,
    authored_micro_simulators,
    is_v3_active,
    is_v4_active,
    load_manifest,
    retired_lab_redirects,
)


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

    def test_send_head_ogg_range_206_and_416_in_memory(self) -> None:
        """Verify .ogg/Opus static audio supports audio/ogg MIME + RFC 9110 206 & 416 ranges."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            # Minimal OggS capture-pattern test payload (32 bytes)
            ogg_payload = b"OggS\x00\x02" + bytes(range(26))
            ogg_file = root / "assets" / "audio" / "real_bench" / "clip.ogg"
            ogg_file.parent.mkdir(parents=True)
            ogg_file.write_bytes(ogg_payload)

            # Full GET (200 OK) advertises audio/ogg and Accept-Ranges: bytes
            h_200, resp_200, err_200 = _make_bare_range_handler(root, "/assets/audio/real_bench/clip.ogg")
            fp_200 = h_200.send_head()
            self.assertIsNotNone(fp_200)
            try:
                h_200._stream_file(fp_200)  # type: ignore[arg-type]
            finally:
                fp_200.close()  # type: ignore[union-attr]
            self.assertEqual(err_200, [])
            self.assertEqual(resp_200[0][0], 200)
            self.assertEqual(resp_200[0][1]["Content-Type"], "audio/ogg")
            self.assertEqual(resp_200[0][1]["Accept-Ranges"], "bytes")
            self.assertEqual(resp_200[0][1]["Content-Length"], str(len(ogg_payload)))
            self.assertEqual(h_200.wfile.getvalue(), ogg_payload)

            # Closed byte-range request (206 Partial Content)
            h_206, resp_206, err_206 = _make_bare_range_handler(
                root, "/assets/audio/real_bench/clip.ogg", headers={"Range": "bytes=0-15"}
            )
            fp_206 = h_206.send_head()
            self.assertIsNotNone(fp_206)
            try:
                h_206._stream_file(fp_206)  # type: ignore[arg-type]
            finally:
                fp_206.close()  # type: ignore[union-attr]
            self.assertEqual(err_206, [])
            self.assertEqual(resp_206[0][0], 206)
            self.assertEqual(resp_206[0][1]["Content-Type"], "audio/ogg")
            self.assertEqual(resp_206[0][1]["Accept-Ranges"], "bytes")
            self.assertEqual(resp_206[0][1]["Content-Range"], "bytes 0-15/32")
            self.assertEqual(resp_206[0][1]["Content-Length"], "16")
            self.assertEqual(h_206.wfile.getvalue(), ogg_payload[:16])
            self.assertTrue(h_206.wfile.getvalue().startswith(b"OggS"))

            # Open-ended byte-range request (206 Partial Content)
            h_open, resp_open, err_open = _make_bare_range_handler(
                root, "/assets/audio/real_bench/clip.ogg", headers={"Range": "bytes=16-"}
            )
            fp_open = h_open.send_head()
            self.assertIsNotNone(fp_open)
            try:
                h_open._stream_file(fp_open)  # type: ignore[arg-type]
            finally:
                fp_open.close()  # type: ignore[union-attr]
            self.assertEqual(err_open, [])
            self.assertEqual(resp_open[0][0], 206)
            self.assertEqual(resp_open[0][1]["Content-Range"], "bytes 16-31/32")
            self.assertEqual(resp_open[0][1]["Content-Length"], "16")
            self.assertEqual(h_open.wfile.getvalue(), ogg_payload[16:])

            # Unsatisfiable byte-range request (416 Range Not Satisfiable)
            h_416, resp_416, err_416 = _make_bare_range_handler(
                root, "/assets/audio/real_bench/clip.ogg", headers={"Range": "bytes=100-"}
            )
            self.assertIsNone(h_416.send_head())
            self.assertEqual(err_416, [])
            self.assertEqual(resp_416[0][0], 416)
            self.assertEqual(resp_416[0][1]["Content-Range"], "bytes */32")
            self.assertEqual(resp_416[0][1]["Accept-Ranges"], "bytes")

    def test_preview_docs_extensions_and_ecosystem_reachable_in_memory(self) -> None:
        """Verify docs/extensions/ and ecosystem/ preview routes serve both .md and on-demand .html."""
        for required_asset in ("docs/extensions", "ecosystem", "assets/audio/real_bench"):
            self.assertIn(required_asset, serve_site.PREVIEW_ASSET_PATHS)

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "docs" / "extensions").mkdir(parents=True)
            (root / "ecosystem").mkdir(parents=True)
            (root / "docs" / "extensions" / "ext_demo.md").write_text(
                "# 扩展选读样例\n\n这是 `docs/extensions/` 预览测试。\n", encoding="utf-8"
            )
            (root / "docs" / "extensions" / "ext_demo_EN.md").write_text(
                "# Extension Sample\n\nPreview check for `docs/extensions/`.\n", encoding="utf-8"
            )
            (root / "ecosystem" / "eco_demo.md").write_text(
                "# 生态导览样例\n\n这是 `ecosystem/` 预览测试。\n", encoding="utf-8"
            )
            (root / "ecosystem" / "eco_demo_EN.md").write_text(
                "# Ecosystem Sample\n\nPreview check for `ecosystem/`.\n", encoding="utf-8"
            )

            # Raw Markdown files return 200 text/markdown
            for md_req in (
                "/docs/extensions/ext_demo.md",
                "/docs/extensions/ext_demo_EN.md",
                "/ecosystem/eco_demo.md",
                "/ecosystem/eco_demo_EN.md",
            ):
                with self.subTest(md_request=md_req):
                    h_md, resp_md, err_md = _make_bare_range_handler(root, md_req)
                    fp_md = h_md.send_head()
                    self.assertIsNotNone(fp_md)
                    try:
                        h_md._stream_file(fp_md)  # type: ignore[arg-type]
                    finally:
                        fp_md.close()  # type: ignore[union-attr]
                    self.assertEqual(err_md, [])
                    self.assertEqual(resp_md[0][0], 200)
                    self.assertEqual(resp_md[0][1]["Content-Type"], "text/markdown; charset=utf-8")

            # Sibling .html requests render on demand with exact lang and relative asset prefix
            html_cases = (
                ("/docs/extensions/ext_demo.html", 'lang="zh-CN"', 'data-asset-prefix="../../"', "扩展选读样例"),
                ("/docs/extensions/ext_demo_EN.html", 'lang="en"', 'data-asset-prefix="../../"', "Extension Sample"),
                ("/ecosystem/eco_demo.html", 'lang="zh-CN"', 'data-asset-prefix="../"', "生态导览样例"),
                ("/ecosystem/eco_demo_EN.html", 'lang="en"', 'data-asset-prefix="../"', "Ecosystem Sample"),
            )
            for html_req, expected_lang, expected_prefix, expected_title in html_cases:
                with self.subTest(html_request=html_req):
                    h_html, resp_html, err_html = _make_bare_range_handler(root, html_req)
                    fp_html = h_html.send_head()
                    self.assertIsNotNone(fp_html)
                    try:
                        h_html._stream_file(fp_html)  # type: ignore[arg-type]
                    finally:
                        fp_html.close()  # type: ignore[union-attr]
                    self.assertEqual(err_html, [])
                    self.assertEqual(resp_html[0][0], 200)
                    self.assertEqual(resp_html[0][1]["Content-Type"], "text/html; charset=utf-8")
                    body = h_html.wfile.getvalue().decode("utf-8")
                    self.assertIn(expected_lang, body)
                    self.assertIn(expected_prefix, body)
                    self.assertIn(expected_title, body)

        # Also verify real repository README endpoints under docs/extensions/ and ecosystem/
        for repo_req, expected_ctype in (
            ("/docs/extensions/README.md", "text/markdown; charset=utf-8"),
            ("/docs/extensions/README.html", "text/html; charset=utf-8"),
            ("/ecosystem/README.md", "text/markdown; charset=utf-8"),
            ("/ecosystem/README.html", "text/html; charset=utf-8"),
        ):
            with self.subTest(repo_request=repo_req):
                h_repo, resp_repo, err_repo = _make_bare_range_handler(ROOT, repo_req)
                fp_repo = h_repo.send_head()
                self.assertIsNotNone(fp_repo)
                fp_repo.close()  # type: ignore[union-attr]
                self.assertEqual(err_repo, [])
                self.assertEqual(resp_repo[0][0], 200)
                self.assertEqual(resp_repo[0][1]["Content-Type"], expected_ctype)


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

            # Derive active labs dynamically from book_manifest.json (compatible with v2.1 17 labs
            # and v3.0/v4.0 14 active labs + 4 retired redirect shells).
            is_v3_plus = is_v3_active(manifest) or is_v4_active(manifest)
            retired_names = (
                {Path(k).name for k in retired_lab_redirects(manifest).keys()}
                if is_v3_plus
                else set()
            )
            seen_files: set[str] = set()
            seen_ids: set[str] = set()
            expected_lab_files: list[str] = []
            for entry in (*authored_labs(manifest), *authored_micro_simulators(manifest)):
                rel = str(entry.get("file") or "").lstrip("/")
                if not rel or rel in seen_files or Path(rel).name in retired_names:
                    continue
                eid = str(entry.get("id") or "").strip().lower()
                if eid and eid in seen_ids:
                    continue
                seen_files.add(rel)
                if eid:
                    seen_ids.add(eid)
                expected_lab_files.append(rel)
            lab_dir = ROOT / "assets" / "readme" / "lab"
            if lab_dir.is_dir():
                for sim_path in sorted(lab_dir.glob("sim*.html")):
                    if sim_path.name in retired_names:
                        continue
                    rel = f"assets/readme/lab/{sim_path.name}"
                    if rel in seen_files:
                        continue
                    m_id = sdb._SIM_ID_RE.match(sim_path.stem)
                    sim_id = m_id.group(1).lower() if m_id else sim_path.stem.lower()
                    if sim_id in seen_ids:
                        continue
                    seen_files.add(rel)
                    seen_ids.add(sim_id)
                    expected_lab_files.append(rel)

            expected_lab_count = len(expected_lab_files)
            self.assertGreaterEqual(expected_lab_count, len(authored_labs(manifest)))
            self.assertEqual(labs["count"], expected_lab_count)
            self.assertEqual(len(labs["labs"]), expected_lab_count)
            if is_v3_plus:
                bundled_names = {Path(item["file"]).name for item in labs["labs"]}
                self.assertTrue(bundled_names.isdisjoint(retired_names))

            # Verify bidirectional compatibility: simulating v3_architecture.active=True filters out
            # all declared retired_lab_redirects shells cleanly.
            v3_manifest = copy.deepcopy(manifest)
            v3_arch = v3_manifest.setdefault("v3_architecture", {})
            v3_arch["active"] = True
            v3_retired = {Path(k).name for k in retired_lab_redirects(v3_manifest).keys()}
            self.assertGreaterEqual(len(v3_retired), 4)
            v3_records = sdb.extract_lab_records(v3_manifest, root=ROOT)
            v3_names = {Path(item["file"]).name for item in v3_records}
            self.assertTrue(v3_names.isdisjoint(v3_retired))
            self.assertGreaterEqual(len(v3_records), len(authored_labs(v3_manifest)))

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
        import re
        from scripts import build_site

        self.assertTrue((site_shell.SITE_ASSETS_SRC / "architectures_app.js").is_file())
        repo_url = site_shell.GITHUB_REPO_URL
        meta_refresh_re = re.compile(r'<meta\s+http-equiv=["\']refresh["\']', re.IGNORECASE)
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
                raw = html_file.read_text(encoding="utf-8")
                # During zh_rewrite, site_en/ may still carry v3 filenames that became
                # legacy redirects in v4; only skip files that are actual redirect stubs.
                if rel in build_site.LEGACY_HTML_REDIRECTS and meta_refresh_re.search(raw):
                    continue
                if meta_refresh_re.search(raw):
                    continue
                checked += 1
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
        self.assertEqual(bap.MAX_OUTPUT_BYTES, 256 * 1024)
        repo_peaks_json = ROOT / bap.DEFAULT_OUTPUT
        if repo_peaks_json.is_file():
            self.assertLess(repo_peaks_json.stat().st_size, bap.MAX_OUTPUT_BYTES)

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

    def test_opus_peaks_empty_and_nonempty_catalog_compatibility_and_256kib_limit(self) -> None:
        """Verify 256 KiB budget and seamless merging of empty vs non-empty audio_peaks_opus.json."""
        self.assertEqual(bap.MAX_OUTPUT_BYTES, 262144)

        # Repo's real audio_peaks_opus.json (empty in v2.1 baseline, populated in v3.0) loads cleanly
        repo_opus = bap.load_opus_peaks(root=ROOT)
        self.assertIsInstance(repo_opus, dict)
        for key, entry in repo_opus.items():
            self.assertIsInstance(key, str)
            self.assertEqual(len(entry["peaks"]), bap.DEFAULT_BINS)

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            tone = struct.pack("<320h", *([12000] * 160 + [-6000] * 160))
            _write_wav(root / "assets" / "audio" / "base.wav", tone, nchannels=1, sampwidth=2, framerate=16000)
            opus_path = root / bap.DEFAULT_OPUS_PEAKS
            out_json = root / bap.DEFAULT_OUTPUT

            # 1. Missing vs empty audio_peaks_opus.json produce bit-identical output
            bytes_without_opus = bap.serialize_compact_json(bap.build_audio_peaks_payload(root=root, num_bins=16))
            opus_path.parent.mkdir(parents=True, exist_ok=True)
            opus_path.write_text(
                json.dumps(
                    {
                        "schema_version": "3.0",
                        "manifest_type": "audio_peaks_opus",
                        "codec": "opus",
                        "num_bins": 16,
                        "count": 0,
                        "peaks": {},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(bap.load_opus_peaks(root=root, num_bins=16), {})
            bytes_with_empty_opus = bap.serialize_compact_json(bap.build_audio_peaks_payload(root=root, num_bins=16))
            self.assertEqual(bytes_with_empty_opus, bytes_without_opus)

            # 2. Non-empty audio_peaks_opus.json (dict + compact list forms) merges & passes --check
            opus_bins_dict = [i * 6 for i in range(16)]
            opus_bins_list = [100 - i * 5 for i in range(16)]
            opus_path.write_text(
                json.dumps(
                    {
                        "schema_version": "3.0",
                        "manifest_type": "audio_peaks_opus",
                        "codec": "opus",
                        "num_bins": 16,
                        "count": 2,
                        "peaks": {
                            "assets/audio/real_bench/clip_dict.ogg": {
                                "duration_sec": 3.25,
                                "sample_rate": 48000,
                                "channels": 1,
                                "peaks": opus_bins_dict,
                            },
                            "assets/audio/real_bench/clip_list.ogg": opus_bins_list,
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc_write = bap.main(["--root", str(root), "--output", str(out_json), "--bins", "16"])
            self.assertEqual(rc_write, 0)
            merged = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(merged["count"], 3)
            self.assertEqual(
                list(merged["files"].keys()),
                [
                    "assets/audio/base.wav",
                    "assets/audio/real_bench/clip_dict.ogg",
                    "assets/audio/real_bench/clip_list.ogg",
                ],
            )
            self.assertEqual(merged["files"]["assets/audio/real_bench/clip_dict.ogg"]["peaks"], opus_bins_dict)
            self.assertEqual(merged["files"]["assets/audio/real_bench/clip_dict.ogg"]["duration_sec"], 3.25)
            self.assertEqual(merged["files"]["assets/audio/real_bench/clip_list.ogg"]["peaks"], opus_bins_list)
            self.assertEqual(merged["files"]["assets/audio/real_bench/clip_list.ogg"]["sample_rate"], 48000)

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc_check = bap.main(["--root", str(root), "--output", str(out_json), "--bins", "16", "--check"])
            self.assertEqual(rc_check, 0)

            # 3. Negative checks: mismatched num_bins, out-of-range bin value, duplicate WAV key
            opus_path.write_text(
                json.dumps({"num_bins": 32, "peaks": {"assets/audio/real_bench/x.ogg": [0] * 16}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                bap.load_opus_peaks(root=root, num_bins=16)

            opus_path.write_text(
                json.dumps({"num_bins": 16, "peaks": {"assets/audio/real_bench/x.ogg": [101] + [0] * 15}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                bap.load_opus_peaks(root=root, num_bins=16)

            opus_path.write_text(
                json.dumps({"num_bins": 16, "peaks": {"assets/audio/base.wav": [0] * 16}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                bap.build_audio_peaks_payload(root=root, num_bins=16)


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


class TestSiteJsAudioAndDepthGuards(unittest.TestCase):
    """Regression guards against root <html> click capture and GainNode vs AudioParam crash."""

    def test_site_js_never_binds_reading_depth_to_html_root_and_uses_audioparam(self) -> None:
        js_text = (ROOT / "scripts" / "site_assets" / "site.js").read_text(encoding="utf-8")
        self.assertNotIn(
            'querySelectorAll("[data-reading-depth]")',
            js_text,
            "Bare [data-reading-depth] selector matches <html data-reading-depth='...'> and triggers toast on any click.",
        )
        self.assertIn(
            'querySelectorAll("button[data-reading-depth], .depth-pill[data-reading-depth]")',
            js_text,
        )
        self.assertIn(
            "gain: gainNode.gain",
            js_text,
            "ensureGainNodeForAudio must expose the AudioParam (gainNode.gain), not the GainNode itself.",
        )
        self.assertNotIn("var entry = { ctx: ctx, src: src, gain: gain };", js_text)

    def test_lab_core_default_tools_match_14_active_tools_without_retired_shells(self) -> None:
        import re

        lab_core_js = (ROOT / "assets" / "readme" / "lab" / "lab_core.js").read_text(encoding="utf-8")
        m_block = re.search(r"var\s+LAB_TOOLS\s*=\s*\[(.*?)\];", lab_core_js, re.S)
        self.assertIsNotNone(m_block, "Could not locate default LAB_TOOLS array in assets/readme/lab/lab_core.js")
        files = re.findall(r'file\s*:\s*["\']([^"\']+)["\']', m_block.group(1))
        self.assertEqual(
            len(files),
            14,
            f"LAB_TOOLS in lab_core.js must list exactly 14 active tools (got {len(files)}: {files})",
        )
        self.assertEqual(len(set(files)), 14, f"Duplicate files in LAB_TOOLS: {files}")
        self.assertIn("sim21_token_packing_mask_formats.html", files)

        manifest = load_manifest()
        retired_names = {Path(k).name for k in retired_lab_redirects(manifest).keys()}
        retired_names.update(
            {
                "sim02_frontend_mel_rf.html",
                "sim14_masked_diffusion_lm.html",
                "sim18_duplex_timeline_microscope.html",
                "sim19_serving_rl_step_sandbox.html",
            }
        )
        leaked = sorted(set(files) & retired_names)
        self.assertEqual(leaked, [], f"Retired redirect shell(s) leaked into lab_core.js LAB_TOOLS: {leaked}")

    def test_all_18_lab_html_files_have_zero_duplicate_static_ids(self) -> None:
        class _StaticIdCollector(HTMLParser):
            def __init__(self) -> None:
                super().__init__(convert_charrefs=False)
                self.ids: list[str] = []
                self._skip_depth = 0

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                t = tag.lower()
                if t in ("script", "style"):
                    self._skip_depth += 1
                    return
                if self._skip_depth > 0:
                    return
                for k, v in attrs:
                    if k.lower() == "id" and v and v.strip():
                        self.ids.append(v.strip())

            def handle_endtag(self, tag: str) -> None:
                if tag.lower() in ("script", "style") and self._skip_depth > 0:
                    self._skip_depth -= 1

        lab_dir = ROOT / "assets" / "readme" / "lab"
        html_files = sorted(
            p for p in lab_dir.glob("*.html") if p.name.startswith(("lab", "sim"))
        )
        self.assertEqual(
            len(html_files),
            18,
            f"Expected 18 browser lab/sim HTML files under assets/readme/lab/, found {len(html_files)}",
        )
        duplicates_by_file: dict[str, list[str]] = {}
        for html_path in html_files:
            parser = _StaticIdCollector()
            parser.feed(html_path.read_text(encoding="utf-8"))
            parser.close()
            seen: set[str] = set()
            dups: list[str] = []
            for elem_id in parser.ids:
                if elem_id in seen and elem_id not in dups:
                    dups.append(elem_id)
                seen.add(elem_id)
            if dups:
                duplicates_by_file[html_path.name] = dups
        self.assertEqual(
            duplicates_by_file,
            {},
            f"Duplicate static id attributes detected in browser labs: {duplicates_by_file}",
        )

    def test_architectures_bundle_paper_figures_and_config_diff_linkage(self) -> None:
        paper_manifest_path = ROOT / "figures" / "papers" / "MANIFEST.json"
        raw_paper_manifest = json.loads(paper_manifest_path.read_text(encoding="utf-8"))
        manifest_items = raw_paper_manifest.get("figures") or raw_paper_manifest.get("items") or []
        expected_paper_count = len(manifest_items)
        self.assertGreaterEqual(
            expected_paper_count,
            87,
            f"Expected at least 87 paper figures in MANIFEST.json, got {expected_paper_count}",
        )

        for lang in ("zh", "en"):
            with self.subTest(lang=lang):
                payload = sdb.parse_architectures_bundle_data(root=ROOT, lang=lang)
                paper_figures = payload.get("paper_figures") or []
                self.assertEqual(
                    len(paper_figures),
                    expected_paper_count,
                    f"Expected {expected_paper_count} paper_figures in {lang} architectures bundle, got {len(paper_figures)}",
                )
                for idx, pf in enumerate(paper_figures):
                    pf_id = pf.get("id") or f"paper[{idx}]"
                    asset = str(pf.get("asset") or "").strip()
                    self.assertTrue(asset, f"{lang} {pf_id} missing non-empty asset")
                    disk_rel = asset[3:] if asset.startswith("../") else asset.lstrip("./")
                    self.assertTrue(
                        (ROOT / disk_rel).is_file(),
                        f"{lang} {pf_id} asset does not resolve to an existing file on disk: {asset!r} -> {disk_rel!r}",
                    )
                    chapter_href = str(pf.get("chapter_href") or "").strip()
                    self.assertTrue(chapter_href, f"{lang} {pf_id} missing non-empty chapter_href")
                    volume = pf.get("volume")
                    self.assertTrue(
                        volume not in (None, ""),
                        f"{lang} {pf_id} missing non-empty volume",
                    )

                config_ids = {
                    str(spec.get("id") or "").strip()
                    for spec in (payload.get("config_specimens") or [])
                    if isinstance(spec, dict) and str(spec.get("id") or "").strip()
                }
                self.assertGreater(len(config_ids), 0, f"{lang} bundle has 0 config_specimens")
                linked_items = [
                    item
                    for item in (*(payload.get("exhibits") or []), *paper_figures)
                    if isinstance(item, dict) and str(item.get("config_id") or "").strip() in config_ids
                ]
                self.assertGreater(
                    len(linked_items),
                    0,
                    f"{lang} architectures bundle must have > 0 items linked to config_specimens (Config Diff filter)",
                )

    def test_site_js_progress_compat_and_no_stale_12_station_string(self) -> None:
        import re

        js_text = (ROOT / "scripts" / "site_assets" / "site.js").read_text(encoding="utf-8")
        self.assertNotIn(
            "已完成实战轨全部 12 站",
            js_text,
            "site.js must not hardcode the stale 12-station builder completion string.",
        )
        m_load = re.search(r"function\s+loadProgressState\s*\([^)]*\)\s*\{.*?\n  \}", js_text, re.S)
        m_save = re.search(r"function\s+saveProgressState\s*\([^)]*\)\s*\{.*?\n  \}", js_text, re.S)
        self.assertIsNotNone(m_load, "Could not locate loadProgressState in site.js")
        self.assertIsNotNone(m_save, "Could not locate saveProgressState in site.js")
        load_src = m_load.group(0)
        save_src = m_save.group(0)
        # Compatibility with home.js omni_progress_v1 fields (`track` and `completed`)
        self.assertRegex(
            load_src,
            r"\bparsed\.track\b",
            "loadProgressState in site.js must read home.js's `track` field from omni_progress_v1",
        )
        self.assertRegex(
            load_src,
            r"\bparsed\.completed\b",
            "loadProgressState in site.js must read home.js's `completed` field from omni_progress_v1",
        )
        self.assertRegex(
            save_src,
            r"\btrack\b",
            "saveProgressState in site.js must write/sync `track` for home.js omni_progress_v1 compatibility",
        )
        self.assertRegex(
            save_src,
            r"\bcompleted\b",
            "saveProgressState in site.js must write/sync `completed` for home.js omni_progress_v1 compatibility",
        )

    def test_global_content_zoom_topbar_css_prepaint_and_js_contract(self) -> None:
        import re

        for lang in ("zh", "en"):
            bar = site_shell.render_topbar(active_tab="overview", lang=lang, rel_prefix="")
            self.assertIn('class="topnav-zoom"', bar)
            self.assertIn('data-zoom-step="-1"', bar)
            self.assertIn("data-zoom-reset", bar)
            self.assertIn('data-zoom-step="1"', bar)
            if lang == "en":
                bar_no_lang = re.sub(r'<a class="topnav-lang"[^>]*>.*?</a>', "", bar)
                self.assertIsNone(mse.CJK_RE.search(bar_no_lang))

        head_html = site_shell.site_head_links("")
        self.assertIn("omni_content_zoom", head_html)
        self.assertIn("--omni-content-zoom", head_html)

        css_text = (ROOT / "scripts" / "site_assets" / "site.css").read_text(encoding="utf-8")
        self.assertIn("html[data-content-zoom] .main", css_text)
        self.assertIn("zoom: var(--omni-content-zoom, 1);", css_text)
        self.assertIn("zoom: 1 !important;", css_text)

        js_text = (ROOT / "scripts" / "site_assets" / "site.js").read_text(encoding="utf-8")
        for token in (
            'var ZOOM_KEY = "omni_content_zoom";',
            "applyContentZoom:",
            "stepContentZoom:",
            "getContentZoom:",
            "getZoomScaleForEl",
        ):
            self.assertIn(token, js_text)

        for home_css in (
            ROOT / "scripts" / "course_home" / "home.css",
            ROOT / "scripts" / "course_home_en" / "home.css",
        ):
            txt = home_css.read_text(encoding="utf-8")
            self.assertIn("body:not(.course-page) .course > :not(.course-header)", txt)


if __name__ == "__main__":
    unittest.main()
