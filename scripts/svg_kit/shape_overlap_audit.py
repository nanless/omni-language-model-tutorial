#!/usr/bin/env python3
"""Headless Chrome audit: rendered ``<text>`` bbox pressed by non-container ``<rect>/<circle>/<ellipse>``.

``chrome_audit.py`` only detects text-vs-text collisions. This audit adds the complementary
check: for each non-empty ``<text>``, intersect its rendered bbox with every shape in the same
SVG, skipping shapes that (a) are the full-canvas background (area > 40 % of the canvas),
(b) fully contain the text bbox (container cards / pills), or (c) are hairlines
(min(width, height) < 2.5 px). Any remaining shape whose intersection covers more than
``--threshold`` (default 0.10) of the text bbox area is reported, with a ``covers`` flag when the
shape is later in document order (painted above the text).

Usage (from repository root):
    .venv/bin/python scripts/svg_kit/shape_overlap_audit.py figures/svg
    .venv/bin/python scripts/svg_kit/shape_overlap_audit.py figures_en/svg --threshold 0.3 --only svg_ch09
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
)

PAGE_JS = r"""
(() => {
  const THR = __THR__;
  const out = [];
  for (const wrap of document.querySelectorAll('.svg-wrap')) {
    const file = wrap.getAttribute('data-file');
    const svg = wrap.querySelector('svg');
    if (!svg) continue;
    const sb = svg.getBoundingClientRect();
    const canvasArea = sb.width * sb.height;
    const shapes = [...svg.querySelectorAll('rect, circle, ellipse')].map((el) => {
      const r = el.getBoundingClientRect();
      return { el, x0: r.left, y0: r.top, x1: r.right, y1: r.bottom, w: r.width, h: r.height };
    }).filter((s) => s.w * s.h < 0.4 * canvasArea && Math.min(s.w, s.h) >= 2.5);
    for (const t of svg.querySelectorAll('text')) {
      const label = (t.textContent || '').trim();
      if (!label) continue;
      const tb = t.getBoundingClientRect();
      if (tb.width < 1 || tb.height < 1) continue;
      const ta = tb.width * tb.height;
      for (const s of shapes) {
        const ix = Math.min(tb.right, s.x1) - Math.max(tb.left, s.x0);
        const iy = Math.min(tb.bottom, s.y1) - Math.max(tb.top, s.y0);
        if (ix <= 0 || iy <= 0) continue;
        const tol = 1.0;
        const contains = s.x0 <= tb.left + tol && s.x1 >= tb.right - tol && s.y0 <= tb.top + tol && s.y1 >= tb.bottom - tol;
        if (contains) continue;
        const frac = (ix * iy) / ta;
        if (frac < THR) continue;
        const covers = Boolean(t.compareDocumentPosition(s.el) & Node.DOCUMENT_POSITION_FOLLOWING);
        out.push({
          file, text: label.slice(0, 48), frac: Math.round(frac * 1000) / 1000, covers,
          shape: s.el.tagName, fill: s.el.getAttribute('fill') || '', op: s.el.getAttribute('opacity') || '',
          tx: Math.round(tb.left - sb.left), ty: Math.round(tb.top - sb.top), tw: Math.round(tb.width), th: Math.round(tb.height),
          sx: Math.round(s.x0 - sb.left), sy: Math.round(s.y0 - sb.top), sw: Math.round(s.w), sh: Math.round(s.h),
        });
      }
    }
  }
  return out;
})()
"""


def find_chrome() -> str:
    for cand in CHROME_CANDIDATES:
        if Path(cand).exists():
            return cand
    found = shutil.which("google-chrome") or shutil.which("chromium")
    if not found:
        raise SystemExit("Chrome/Chromium not found")
    return found


def run(svg_dir: Path, threshold: float, only: list[str]) -> list[dict]:
    if not svg_dir.is_dir():
        raise SystemExit(f"ERROR: SVG directory not found: {svg_dir}")
    files = sorted(p for p in svg_dir.glob("*.svg") if not only or any(tok in p.name for tok in only))
    if not files:
        raise SystemExit(f"ERROR: no SVG files matched in {svg_dir} (only={only!r})")
    blocks = []
    for p in files:
        raw = p.read_text(encoding="utf-8")
        raw = raw[raw.index("<svg"):] if "<svg" in raw else raw
        blocks.append(f'<div class="svg-wrap" data-file="{html.escape(p.name)}">{raw}</div>')
    js = PAGE_JS.replace("__THR__", repr(float(threshold)))
    doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        "body{margin:0;padding:16px;background:#fff}.svg-wrap{margin-bottom:16px;width:1140px}"
        ".svg-wrap>svg{display:block;width:1140px;height:auto}</style></head><body>"
        + "\n".join(blocks)
        + "<pre id='out'></pre><script>window.addEventListener('load',()=>setTimeout(()=>{"
        "document.getElementById('out').textContent=JSON.stringify("
        + js
        + ");},800));</script></body></html>"
    )
    with tempfile.TemporaryDirectory(prefix="shape_overlap_") as td:
        page = Path(td) / "audit.html"
        page.write_text(doc, encoding="utf-8")
        proc = subprocess.run(
            [
                find_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox",
                f"--user-data-dir={td}/profile", "--window-size=1280,1000",
                "--virtual-time-budget=20000", "--dump-dom", f"file://{page}",
            ],
            capture_output=True, text=True, check=False, timeout=300,
        )
    if proc.returncode != 0:
        raise SystemExit(f"ERROR: headless Chrome exited with code {proc.returncode}:\n{proc.stderr[-800:]}")
    dom = proc.stdout
    start = dom.find("<pre id=\"out\">")
    if start < 0:
        raise SystemExit("audit page produced no output:\n" + proc.stderr[-800:])
    body = dom[start + len("<pre id=\"out\">"): dom.index("</pre>", start)]
    return json.loads(html.unescape(body))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("svg_dir", type=Path)
    ap.add_argument("--threshold", type=float, default=0.10, help="min fraction of text bbox covered (default 0.10)")
    ap.add_argument("--only", default="", help="comma-separated filename substrings")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--fail-above", type=float, default=None, help="exit 1 if any finding >= this fraction")
    args = ap.parse_args(argv)
    only = [t.strip() for t in args.only.split(",") if t.strip()]
    rows = run(args.svg_dir.resolve(), args.threshold, only)
    rows.sort(key=lambda r: (-r["frac"], r["file"]))
    for r in rows:
        print(
            f"{r['frac']:.2f} {'COVER' if r['covers'] else 'under'} {r['file']} | {r['text']!r} "
            f"text@({r['tx']},{r['ty']},{r['tw']}x{r['th']}) {r['shape']}@({r['sx']},{r['sy']},{r['sw']}x{r['sh']}) fill={r['fill']}"
        )
    print(f"[SHAPE-OVERLAP] {args.svg_dir}: {len(rows)} findings (threshold {args.threshold})")
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.fail_above is not None and any(r["frac"] >= args.fail_above for r in rows):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
