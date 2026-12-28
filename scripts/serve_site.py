#!/usr/bin/env python3
"""Zero-dependency local HTTP static file server with RFC 9110 §14.2 206 Partial Content support.

Designed for previewing the offline `omni-language-model-tutorial` course site (`site/` and `site_en/`)
with full audio seek/range scrubbing across WAV and OGG/Opus clips and cross-directory asset access
(`figures/`, `figures/papers/`, `codes/`, `assets/`, `assets/audio/real_bench/`,
`docs/extensions/`, `ecosystem/`, `scripts/vendor/mathjax-3.2.2/`, `dist/PDF_MANIFEST.json`).

Usage:
    python3 scripts/serve_site.py
    python3 scripts/serve_site.py --host 127.0.0.1 --port 8877
    python3 scripts/serve_site.py --port 9000 --directory /path/to/repo
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import errno
import functools
import io
import os
import posixpath
import threading
import urllib.parse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO

CHUNK_SIZE = 64 * 1024  # 64 KiB streaming buffer
_SCRIPT_PATH = Path(__file__).resolve()
_DEFAULT_ROOT = _SCRIPT_PATH.parent.parent
if str(_DEFAULT_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_ROOT))

_GUIDE_RENDER_CACHE: dict[tuple[str, int], bytes] = {}
_GUIDE_RENDER_LOCK = threading.Lock()

# Documented repository-relative directories and manifest paths supported for local preview.
PREVIEW_ASSET_PATHS: tuple[str, ...] = (
    "site",
    "site_en",
    "figures",
    "figures/papers",
    "figures_en",
    "codes",
    "assets",
    "assets/audio/real_bench",
    "docs",
    "docs/extensions",
    "ecosystem",
    "schema",
    "scripts/vendor/mathjax-3.2.2",
    "dist/PDF_MANIFEST.json",
)

EXPLICIT_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".pdf": "application/pdf",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
}


class UnsatisfiableRangeError(ValueError):
    """Raised when a syntactically valid byte range cannot be satisfied for the file size."""


class _InvalidPathError(ValueError):
    """Raised when a request path contains illegal characters such as NUL bytes."""


class _PathTraversalError(PermissionError):
    """Raised when a request path escapes the configured serve root or targets forbidden paths."""


class _PathResolutionError(OSError):
    """Raised when resolving a request path fails due to symlink loops or OS path errors."""


def parse_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    """Parse a single RFC 9110 §14.2 byte-range header into an inclusive ``(start, end)`` tuple.

    Supported forms:
        - ``bytes=start-end``
        - ``bytes=start-``
        - ``bytes=-suffix``

    Returns:
        Inclusive ``(start, end)`` byte offsets clamped to ``[0, file_size - 1]``,
        or ``None`` if the header is syntactically invalid, uses an unsupported unit,
        or specifies multiple ranges (caller responds with HTTP 200 OK).

    Raises:
        UnsatisfiableRangeError: If the byte range is syntactically valid but cannot
            be satisfied for ``file_size`` (caller responds with HTTP 416).
    """
    if not isinstance(range_header, str):
        return None

    header = range_header.strip()
    if len(header) < 6 or header[:6].lower() != "bytes=":
        return None

    spec = header[6:].strip()
    if not spec or "," in spec or "-" not in spec:
        return None

    start_str, _, end_str = spec.partition("-")
    if "-" in end_str:
        return None

    start_str = start_str.strip()
    end_str = end_str.strip()

    if not start_str and not end_str:
        return None

    if not start_str:
        # Suffix byte range: bytes=-suffix
        if not (end_str.isascii() and end_str.isdigit()):
            return None
        suffix = int(end_str)
        if file_size <= 0 or suffix <= 0:
            raise UnsatisfiableRangeError(
                f"Unsatisfiable suffix byte range {range_header!r} for file size {file_size}"
            )
        start = max(0, file_size - suffix)
        end = file_size - 1
        return start, end

    if not (start_str.isascii() and start_str.isdigit()):
        return None
    start = int(start_str)

    if not end_str:
        # Open-ended byte range: bytes=start-
        if file_size <= 0 or start >= file_size:
            raise UnsatisfiableRangeError(f"Range start {start} >= file size {file_size}")
        return start, file_size - 1

    # Closed byte range: bytes=start-end
    if not (end_str.isascii() and end_str.isdigit()):
        return None
    end = int(end_str)
    if end < start:
        return None
    if file_size <= 0 or start >= file_size:
        raise UnsatisfiableRangeError(f"Range start {start} >= file size {file_size}")
    if end >= file_size:
        end = file_size - 1
    return start, end


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server with SO_REUSEADDR, daemon worker threads, and larger queue."""

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


class SiteRangeRequestHandler(SimpleHTTPRequestHandler):
    """Static HTTP handler with RFC 9110 §14.2 206 Range, root redirect, and traversal guard."""

    timeout = 30
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        **EXPLICIT_MIME_TYPES,
    }
    allow_dir_listing: bool = False
    root_redirect: str = "/site/index.html"

    def __init__(
        self,
        *args,
        directory: str | None = None,
        allow_dir_listing: bool | None = None,
        root_redirect: str | None = None,
        **kwargs,
    ):
        root = Path(directory or _DEFAULT_ROOT).resolve()
        self._serve_root = root
        self._allow_dir_listing = (
            self.allow_dir_listing if allow_dir_listing is None else allow_dir_listing
        )
        self._root_redirect = self.root_redirect if root_redirect is None else root_redirect
        self._byte_range: tuple[int, int] | None = None
        super().__init__(*args, directory=str(root), **kwargs)

    def guess_type(self, path: str) -> str:
        _, ext = posixpath.splitext(str(path))
        explicit = EXPLICIT_MIME_TYPES.get(ext.lower())
        if explicit is not None:
            return explicit
        return super().guess_type(path)

    def translate_path(self, path: str) -> str:
        raw_url_path = path.split("?", 1)[0].split("#", 1)[0]
        decoded_path = urllib.parse.unquote(raw_url_path)
        if "\x00" in raw_url_path or "\x00" in decoded_path:
            raise _InvalidPathError(f"NUL byte in request path: {path!r}")

        # Reject backslashes and explicit parent-directory traversal attempts
        if "\\" in raw_url_path or "\\" in decoded_path:
            raise _PathTraversalError(f"Backslash is forbidden in path: {path!r}")

        # Check double-encoded traversal as well as direct '..' segments
        double_decoded = urllib.parse.unquote(decoded_path)
        for candidate in (decoded_path, double_decoded):
            segments = candidate.split("/")
            if any(seg == ".." for seg in segments):
                raise _PathTraversalError(f"Parent traversal segment forbidden: {path!r}")
            if any(seg.startswith(".") and seg not in ("", ".") for seg in segments):
                raise _PathTraversalError(f"Hidden path segment forbidden: {path!r}")

        # Build target strictly under _serve_root without letting super() silently clamp '..'
        rel_parts = [seg for seg in decoded_path.split("/") if seg and seg != "."]
        target = self._serve_root.joinpath(*rel_parts) if rel_parts else self._serve_root

        try:
            resolved = target.resolve()
        except ValueError as exc:
            raise _InvalidPathError(f"Invalid filesystem path: {path!r}") from exc
        except (RuntimeError, OSError) as exc:
            if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM):
                raise _PathTraversalError(f"Permission denied resolving path: {path!r}") from exc
            raise _PathResolutionError(f"Unable to resolve path: {path!r}") from exc

        if not resolved.is_relative_to(self._serve_root):
            raise _PathTraversalError(f"Path escapes serve root: {path!r}")
        resolved_rel_parts = resolved.relative_to(self._serve_root).parts
        if any(part.startswith(".") for part in resolved_rel_parts):
            raise _PathTraversalError(f"Resolved hidden path forbidden: {path!r}")
        return str(resolved)

    def _send_range_not_satisfiable(self, file_size: int) -> None:
        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
        self.send_header("Content-Range", f"bytes */{file_size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _registered_guide_md_redirect(self, resolved_path: str, query: str) -> str | None:
        """Return `/docs/<stem>.html` redirect location for registered `/docs/<stem>.md` unless `?raw=1`."""
        target = Path(resolved_path)
        try:
            rel = target.relative_to(self._serve_root)
        except ValueError:
            return None
        if len(rel.parts) != 2 or rel.parts[0] != "docs" or not rel.parts[1].endswith(".md"):
            return None
        stem = rel.parts[1][:-3]
        try:
            from scripts import stage_pages
        except Exception:
            return None
        if stem not in stage_pages.GUIDES or not target.is_file():
            return None
        qs = urllib.parse.parse_qs(query, keep_blank_values=True)
        if "1" in qs.get("raw", []):
            return None
        location = f"/docs/{stem}.html"
        if query:
            location = f"{location}?{query}"
        return location

    def _try_render_guide_in_memory(self, resolved_path: str) -> tuple[bytes, float] | None:
        """Render /docs/<stem>.html, /docs/extensions/<stem>.html, or /ecosystem/<stem>.html on demand."""
        target = Path(resolved_path)
        try:
            rel = target.relative_to(self._serve_root)
        except ValueError:
            return None
        if not rel.parts or not rel.parts[-1].endswith(".html"):
            return None

        if len(rel.parts) == 2 and rel.parts[0] == "docs":
            stem = rel.parts[1][:-5]
            try:
                from scripts import stage_pages
            except Exception:
                return None
            if stem not in stage_pages.GUIDES:
                return None
            md_path = (self._serve_root / "docs" / f"{stem}.md").resolve()
            if not md_path.is_relative_to(self._serve_root) or not md_path.is_file():
                return None
            st = md_path.stat()
            cache_key = (str(md_path), st.st_mtime_ns)
            with _GUIDE_RENDER_LOCK:
                cached = _GUIDE_RENDER_CACHE.get(cache_key)
            if cached is not None:
                return cached, st.st_mtime
            html = stage_pages.render_guide_html(
                stem,
                base_dir=self._serve_root,
                strict_evidence_search=False,
            )
            payload = html.encode("utf-8")
            with _GUIDE_RENDER_LOCK:
                for old_key in [k for k in _GUIDE_RENDER_CACHE if k[0] == str(md_path)]:
                    _GUIDE_RENDER_CACHE.pop(old_key, None)
                _GUIDE_RENDER_CACHE[cache_key] = payload
            return payload, st.st_mtime

        if (
            (len(rel.parts) == 3 and rel.parts[0] == "docs" and rel.parts[1] == "extensions")
            or (len(rel.parts) == 2 and rel.parts[0] == "ecosystem")
        ):
            return self._try_render_markdown_subpage_in_memory(rel)
        return None

    def _try_render_markdown_subpage_in_memory(self, rel: Path) -> tuple[bytes, float] | None:
        """Render docs/extensions/<stem>.html or ecosystem/<stem>.html from its sibling .md file."""
        stem = rel.parts[-1][:-5]
        md_rel = rel.with_name(f"{stem}.md")
        md_path = (self._serve_root / md_rel).resolve()
        if not md_path.is_relative_to(self._serve_root):
            return None
        if any(part.startswith(".") for part in md_path.relative_to(self._serve_root).parts):
            return None
        if not md_path.is_file():
            return None
        st = md_path.stat()
        cache_key = (str(md_path), st.st_mtime_ns)
        with _GUIDE_RENDER_LOCK:
            cached = _GUIDE_RENDER_CACHE.get(cache_key)
        if cached is not None:
            return cached, st.st_mtime

        try:
            from html import escape as html_escape
            from scripts import stage_pages
            from scripts.build_site import SITE_CSS, enhance_tables, render_markdown
        except Exception:
            return None

        raw_md = md_path.read_text(encoding="utf-8")
        is_en = stem.endswith("_EN") or stem.endswith("-en")
        language = "en" if is_en else "zh-CN"
        depth = len(rel.parts) - 1
        rel_prefix = "../" * depth
        title = stem
        for ln in raw_md.splitlines():
            stripped = ln.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                break
        body = enhance_tables(render_markdown(raw_md), english=is_en)
        topbar = stage_pages.GUIDE_TOPBAR_HTML_EN if is_en else stage_pages.GUIDE_TOPBAR_HTML
        if rel_prefix != "../":
            topbar = topbar.replace('href="../', f'href="{rel_prefix}')
        html = (
            f'<!doctype html><html lang="{language}" data-asset-prefix="{rel_prefix}"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html_escape(title)}</title>'
            + stage_pages.THEME_INIT_SCRIPT
            + '<style>' + SITE_CSS + stage_pages.GUIDE_CHROME_CSS + '</style>'
            '<script>window.MathJax={tex:{inlineMath:[["$","$"]],displayMath:[["$$","$$"]]}}</script>'
            f'<script defer src="{rel_prefix}scripts/vendor/mathjax-3.2.2/tex-svg.js"></script></head><body>'
            + topbar
            + '<main class="main">' + body + '</main>'
            + stage_pages.GUIDE_THEME_TOGGLE_SCRIPT
            + '</body></html>'
        )
        payload = html.encode("utf-8")
        with _GUIDE_RENDER_LOCK:
            for old_key in [k for k in _GUIDE_RENDER_CACHE if k[0] == str(md_path)]:
                _GUIDE_RENDER_CACHE.pop(old_key, None)
            _GUIDE_RENDER_CACHE[cache_key] = payload
        return payload, st.st_mtime

    def _send_stream_with_range(
        self,
        stream: BinaryIO,
        *,
        ctype: str,
        file_size: int,
        mtime: float,
    ) -> BinaryIO | None:
        try:
            range_header = self.headers.get("Range")
            if range_header is not None:
                try:
                    parsed_range = parse_byte_range(range_header, file_size)
                except UnsatisfiableRangeError:
                    stream.close()
                    self._send_range_not_satisfiable(file_size)
                    return None

                if parsed_range is not None:
                    start, end = parsed_range
                    content_length = end - start + 1
                    self._byte_range = (start, end)
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                    self.send_header("Content-Length", str(content_length))
                    self.send_header("Last-Modified", self.date_time_string(mtime))
                    self.end_headers()
                    return stream

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(file_size))
            self.send_header("Last-Modified", self.date_time_string(mtime))
            self.end_headers()
            return stream
        except Exception:
            stream.close()
            raise

    def send_head(self) -> BinaryIO | None:
        self._byte_range = None
        parsed = urllib.parse.urlsplit(self.path)

        # Default '/' redirects to /site/index.html (preserving query string if present)
        if parsed.path in ("", "/") and self._root_redirect:
            location = self._root_redirect
            if parsed.query:
                sep = "&" if "?" in location else "?"
                location = f"{location}{sep}{parsed.query}"
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", location)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None

        try:
            path = self.translate_path(self.path)
        except _InvalidPathError:
            self.send_error(HTTPStatus.BAD_REQUEST, "Bad Request")
            return None
        except _PathTraversalError:
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return None
        except _PathResolutionError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        served_from_dir = False
        if os.path.isdir(path):
            if not parsed.path.endswith("/"):
                stripped = parsed.path.lstrip("/")
                clean_path = f"/{stripped}/" if stripped else "/"
                new_url = urllib.parse.urlunsplit(("", "", clean_path, parsed.query, ""))
                self.send_response(HTTPStatus.MOVED_PERMANENTLY)
                self.send_header("Location", new_url)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None

            for index_name in ("index.html", "index.htm"):
                try:
                    candidate = Path(path, index_name).resolve()
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST, "Bad Request")
                    return None
                except (RuntimeError, OSError) as exc:
                    if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM):
                        self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                    else:
                        self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                    return None
                if not candidate.is_relative_to(self._serve_root):
                    self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                    return None
                if candidate.is_file():
                    path = str(candidate)
                    served_from_dir = True
                    break
            else:
                if self._allow_dir_listing:
                    return self.list_directory(path)
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return None

        if not served_from_dir and parsed.path.endswith("/"):
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        if not served_from_dir:
            guide_redirect = self._registered_guide_md_redirect(path, parsed.query)
            if guide_redirect is not None:
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", guide_redirect)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None

        ctype = self.guess_type(path)
        try:
            f = open(path, "rb")
        except OSError:
            rendered_guide = self._try_render_guide_in_memory(path)
            if rendered_guide is not None:
                payload, guide_mtime = rendered_guide
                return self._send_stream_with_range(
                    io.BytesIO(payload),
                    ctype="text/html; charset=utf-8",
                    file_size=len(payload),
                    mtime=guide_mtime,
                )
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        fs = os.fstat(f.fileno())
        return self._send_stream_with_range(
            f,
            ctype=ctype,
            file_size=fs.st_size,
            mtime=fs.st_mtime,
        )

    def _stream_file(self, source: BinaryIO) -> None:
        if self._byte_range is not None:
            start, end = self._byte_range
            remaining = end - start + 1
            source.seek(start)
            while remaining > 0:
                chunk = source.read(min(CHUNK_SIZE, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)
            return

        while True:
            chunk = source.read(CHUNK_SIZE)
            if not chunk:
                break
            self.wfile.write(chunk)

    def do_GET(self) -> None:
        f = None
        try:
            f = self.send_head()
            if f is not None:
                self._stream_file(f)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            return
        except OSError as exc:
            if exc.errno in (errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED):
                return
            raise
        finally:
            if f is not None:
                f.close()

    def do_HEAD(self) -> None:
        f = None
        try:
            f = self.send_head()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            return
        except OSError as exc:
            if exc.errno in (errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED):
                return
            raise
        finally:
            if f is not None:
                f.close()

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            return
        except OSError as exc:
            if exc.errno in (errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED):
                return
            raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-dependency local preview server for omni-language-model-tutorial (HTTP 206 Range enabled)."
    )
    parser.add_argument(
        "--host",
        "--bind",
        dest="host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8877,
        help="TCP port to listen on (default: 8877)",
    )
    parser.add_argument(
        "-d",
        "--directory",
        default=str(_DEFAULT_ROOT),
        help=f"Repository root directory to serve (default: {_DEFAULT_ROOT})",
    )
    parser.add_argument(
        "--allow-dir-listing",
        action="store_true",
        default=False,
        help="Allow directory listings when index.html is absent (default: disabled)",
    )
    parser.add_argument(
        "--no-root-redirect",
        action="store_true",
        default=False,
        help="Disable automatic redirect from '/' to '/site/index.html'",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    serve_root = Path(args.directory).resolve()
    if not serve_root.is_dir():
        print(f"Error: directory does not exist: {serve_root}", file=sys.stderr)
        return 1

    handler_cls = functools.partial(
        SiteRangeRequestHandler,
        directory=str(serve_root),
        allow_dir_listing=args.allow_dir_listing,
        root_redirect="" if args.no_root_redirect else "/site/index.html",
    )
    with ReusableThreadingHTTPServer((args.host, args.port), handler_cls) as httpd:
        host, port = httpd.server_address[:2]
        print(
            f"Serving {serve_root} at http://{host}:{port}/ (HTTP 206 Range enabled)\n"
            f"  ZH site : http://{host}:{port}/site/index.html  (Labs: http://{host}:{port}/site/index.html#course-labs)\n"
            f"  EN site : http://{host}:{port}/site_en/index.html  (Labs: http://{host}:{port}/site_en/index.html#course-labs)",
            flush=True,
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down preview server.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
