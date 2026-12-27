#!/usr/bin/env python3
"""Shared headless Google Chrome getBBox() geometric & typography auditor for SVGs.

Audits any SVG directory (e.g. ``figures/svg`` for Chinese or ``figures_en/svg`` for
English) inside a real headless Chromium/Chrome browser via CDP and reports:
  - ``outOfBounds``   : rendered text bbox exceeding the SVG ``viewBox`` (tol = 2.0 px)
  - ``textOverlaps``  : pairwise rendered text bbox overlap (> 12% of smaller box area)
  - ``rectOverflows`` : text centered inside a card/pill rect overflowing its bounds (> 2.5 px)
  - ``tinyTexts``     : effective font-size below the per-file typography floor
  - ``circledDigits`` : rendered circled digits ``U+2460..U+2473`` (optional; enabled for EN)

Per-file typography floors:
  - Legacy SVGs (existing 45 instructional diagrams):
        ``min_font_px = 8.0``, ``min_prose_font_px = 8.5`` (text length >= 24 chars)
  - New architecture diagrams (``svg_arch_*.svg``):
        ``arch_min_font_px = 9.0``, ``arch_min_prose_font_px = 9.5`` (text length >= 24 chars)

Usage (from repository root):
    .venv/bin/python scripts/svg_kit/chrome_audit.py figures/svg --lang zh
    .venv/bin/python scripts/svg_kit/chrome_audit.py figures_en/svg --lang en
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import subprocess
import tempfile

DEFAULT_MIN_FONT_PX: float = 8.0
DEFAULT_MIN_PROSE_FONT_PX: float = 8.5
ARCH_SVG_PREFIX: str = "svg_arch_"
ARCH_MIN_FONT_PX: float = 9.0
ARCH_MIN_PROSE_FONT_PX: float = 9.5

CHROME_AUDIT_JS = r"""
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import net from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const configPath = resolve(process.argv[2]);
const cfg = JSON.parse(readFileSync(configPath, "utf-8"));

const svgDir = resolve(cfg.svgDir);
const jsonOut = cfg.jsonOut ? resolve(cfg.jsonOut) : null;
const minFontPx = Number.isFinite(Number(cfg.minFontPx)) ? Number(cfg.minFontPx) : 8.0;
const minProseFontPx = Number.isFinite(Number(cfg.minProseFontPx)) ? Number(cfg.minProseFontPx) : 8.5;
const archPrefix = typeof cfg.archPrefix === "string" ? cfg.archPrefix : "svg_arch_";
const archMinFontPx = Number.isFinite(Number(cfg.archMinFontPx)) ? Number(cfg.archMinFontPx) : 9.0;
const archMinProseFontPx = Number.isFinite(Number(cfg.archMinProseFontPx)) ? Number(cfg.archMinProseFontPx) : 9.5;
const checkCircledDigits = cfg.checkCircledDigits !== false;
const htmlLang = typeof cfg.htmlLang === "string" && cfg.htmlLang ? cfg.htmlLang : "en";
const onlyTokens = Array.isArray(cfg.only) ? cfg.only.filter(Boolean) : [];
const label = typeof cfg.label === "string" && cfg.label ? cfg.label : svgDir;

const chromeCandidates = [
  process.env.CHROME_BIN,
  process.env.CHROME_PATH,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/Applications/Chromium.app/Contents/MacOS/Chromium",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
].filter(Boolean);

const chromePath = chromeCandidates.find(p => existsSync(p));
if (!chromePath) {
  console.error("[SVG-AUDIT] Chrome/Chromium not found.");
  process.exit(2);
}

let files = readdirSync(svgDir).filter(f => f.endsWith(".svg")).sort();
if (onlyTokens.length) {
  files = files.filter(f => onlyTokens.some(tok => f.includes(tok)));
}
if (!files.length) {
  console.error("[SVG-AUDIT] No SVG files found in", svgDir);
  process.exit(2);
}

function getFreePort() {
  return new Promise((res, rej) => {
    const srv = net.createServer();
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      srv.close(() => res(addr.port));
    });
    srv.on("error", rej);
  });
}

const tmpDir = mkdtempSync(join(tmpdir(), "svg-chrome-audit-"));
const htmlPath = join(tmpDir, "audit.html");
const blocks = files.map(f => {
  const raw = readFileSync(join(svgDir, f), "utf-8").replace(/^<\?xml[^>]*\?>\s*/i, "");
  return `<div class="svg-wrap" data-file="${f}">${raw}</div>`;
}).join("\n");

const html = `<!DOCTYPE html>
<html lang="${htmlLang}">
<head>
<meta charset="utf-8"/>
<style>
  body { margin: 0; padding: 16px; background: #fff; }
  .svg-wrap { margin-bottom: 16px; width: 1140px; }
  .svg-wrap > svg { display: block; width: 1140px; height: auto; }
</style>
</head>
<body>
${blocks}
</body>
</html>`;
writeFileSync(htmlPath, html, "utf-8");

const port = await getFreePort();
const userDataDir = join(tmpDir, "profile");
mkdirSync(userDataDir, { recursive: true });

const proc = spawn(chromePath, [
  "--headless=new",
  "--disable-gpu",
  "--no-sandbox",
  "--disable-dev-shm-usage",
  `--remote-debugging-port=${port}`,
  `--user-data-dir=${userDataDir}`,
  "--window-size=1280,1000",
  "about:blank",
], { stdio: ["ignore", "pipe", "pipe"], detached: process.platform !== "win32" });

async function waitForDevTools(p, timeoutMs = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const resp = await fetch(`http://127.0.0.1:${p}/json/list`);
      if (resp.ok) {
        const list = await resp.json();
        const page = list.find(t => t.type === "page" && t.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }
    } catch {}
    await delay(120);
  }
  throw new Error("Chrome DevTools did not start in time");
}

class CDP {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
    this.ready = new Promise((res, rej) => {
      this.ws.addEventListener("open", res);
      this.ws.addEventListener("error", rej);
    });
    this.ws.addEventListener("message", ev => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { res, rej } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rej(new Error(msg.error.message));
        else res(msg.result);
      }
    });
  }
  async send(method, params = {}) {
    await this.ready;
    const id = ++this.id;
    return new Promise((res, rej) => {
      this.pending.set(id, { res, rej });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  close() {
    try { this.ws.close(); } catch {}
  }
}

async function main() {
  let cdp = null;
  try {
    const wsUrl = await waitForDevTools(port);
    cdp = new CDP(wsUrl);
    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Page.navigate", { url: `file://${htmlPath}` });
    await delay(1200);

    const evalExpr = `(() => {
    const MIN_FONT_PX = ${JSON.stringify(minFontPx)};
    const MIN_PROSE_FONT_PX = ${JSON.stringify(minProseFontPx)};
    const ARCH_PREFIX = ${JSON.stringify(archPrefix)};
    const ARCH_MIN_FONT_PX = ${JSON.stringify(archMinFontPx)};
    const ARCH_MIN_PROSE_FONT_PX = ${JSON.stringify(archMinProseFontPx)};
    const CHECK_CIRCLED = ${JSON.stringify(checkCircledDigits)};
    const CIRCLED_RE = /[\\u2460-\\u2473]/g;
    const results = [];
    for (const wrap of document.querySelectorAll(".svg-wrap")) {
      const file = wrap.getAttribute("data-file");
      const isArch = Boolean(ARCH_PREFIX) && file.startsWith(ARCH_PREFIX);
      const fileMinFontPx = isArch ? Math.max(MIN_FONT_PX, ARCH_MIN_FONT_PX) : MIN_FONT_PX;
      const fileMinProseFontPx = isArch
        ? Math.max(MIN_PROSE_FONT_PX, ARCH_MIN_PROSE_FONT_PX)
        : MIN_PROSE_FONT_PX;
      const svg = wrap.querySelector("svg");
      const vb = {
        x: svg.viewBox.baseVal.x,
        y: svg.viewBox.baseVal.y,
        w: svg.viewBox.baseVal.width,
        h: svg.viewBox.baseVal.height,
      };
      const rootCtm = svg.getScreenCTM();
      const invRoot = rootCtm ? rootCtm.inverse() : null;
      const viewScaleY = rootCtm ? (Math.hypot(rootCtm.c, rootCtm.d) || 1.0) : 1.0;
      const toRoot = (el, bb) => {
        let x0 = bb.x, y0 = bb.y, x1 = bb.x + bb.width, y1 = bb.y + bb.height;
        const elCtm = el.getScreenCTM();
        if (invRoot && elCtm) {
          const m = invRoot.multiply(elCtm);
          const pts = [
            [bb.x, bb.y],
            [bb.x + bb.width, bb.y],
            [bb.x, bb.y + bb.height],
            [bb.x + bb.width, bb.y + bb.height],
          ].map(([cx, cy]) => [m.a * cx + m.c * cy + m.e, m.b * cx + m.d * cy + m.f]);
          x0 = Math.min(...pts.map(p => p[0]));
          x1 = Math.max(...pts.map(p => p[0]));
          y0 = Math.min(...pts.map(p => p[1]));
          y1 = Math.max(...pts.map(p => p[1]));
        }
        return { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0, area: Math.max(0, x1 - x0) * Math.max(0, y1 - y0) };
      };

      const outOfBounds = [];
      const textOverlaps = [];
      const rectOverflows = [];
      const tinyTexts = [];
      const circledDigits = [];
      const textBoxes = [];
      let minFontSize = null;
      let minFontText = null;

      // Collect candidate tight rects (pills / bars / cards)
      const rects = [];
      for (const r of svg.querySelectorAll("rect")) {
        const bb = r.getBBox();
        if (bb.width < 18 || bb.height < 12) continue;
        if (bb.width >= vb.w - 6 && bb.height >= vb.h - 6) continue;
        const b = toRoot(r, bb);
        rects.push({ el: r, ...b });
      }
      rects.sort((a, b) => a.area - b.area);

      for (const t of svg.querySelectorAll("text")) {
        const txt = (t.textContent || "").replace(/\\s+/g, " ").trim();
        if (!txt) continue;

        // Check circled digits U+2460..U+2473 in rendered DOM text when enabled
        if (CHECK_CIRCLED) {
          const circledMatches = txt.match(CIRCLED_RE);
          if (circledMatches) {
            circledDigits.push({
              text: txt.slice(0, 70),
              chars: [...new Set(circledMatches)],
            });
          }
        }

        // Measure effective SVG font size and rendered viewport pixel size
        const rawFs = parseFloat(window.getComputedStyle(t).fontSize);
        let scaleY = 1.0;
        const elCtm = t.getScreenCTM();
        if (invRoot && elCtm) {
          const m = invRoot.multiply(elCtm);
          scaleY = Math.hypot(m.c, m.d) || 1.0;
        }
        const effFs = Number.isFinite(rawFs) ? rawFs * scaleY : NaN;
        const renderedFs = Number.isFinite(effFs) ? effFs * viewScaleY : NaN;
        if (Number.isFinite(effFs)) {
          if (minFontSize === null || effFs < minFontSize) {
            minFontSize = effFs;
            minFontText = txt.slice(0, 70);
          }
          const threshold =
            txt.length >= 24
              ? Math.max(fileMinFontPx, fileMinProseFontPx)
              : fileMinFontPx;
          if (effFs + 1e-3 < threshold) {
            tinyTexts.push({
              text: txt.slice(0, 70),
              effFs: +effFs.toFixed(2),
              renderedFs: Number.isFinite(renderedFs) ? +renderedFs.toFixed(2) : null,
              len: txt.length,
              threshold: +threshold.toFixed(2),
            });
          }
        }

        let bb;
        try { bb = t.getBBox(); } catch { continue; }
        if (!bb || bb.width <= 0 || bb.height <= 0) continue;
        const b = toRoot(t, bb);
        const tol = 2.0;
        if (b.x0 < vb.x - tol || b.y0 < vb.y - tol || b.x1 > vb.x + vb.w + tol || b.y1 > vb.y + vb.h + tol) {
          outOfBounds.push({
            text: txt.slice(0, 70),
            bbox: [+b.x0.toFixed(1), +b.y0.toFixed(1), +b.x1.toFixed(1), +b.y1.toFixed(1)],
            viewBox: [+vb.x.toFixed(1), +vb.y.toFixed(1), +vb.w.toFixed(1), +vb.h.toFixed(1)],
          });
        }
        textBoxes.push({ el: t, text: txt.slice(0, 70), ...b });

        // Check if text anchor center lies inside a tight pill/header/card rect and overflows horizontally
        const cx = 0.5 * (b.x0 + b.x1);
        const cy = 0.5 * (b.y0 + b.y1);
        const enc = rects.find(r => cx >= r.x0 && cx <= r.x1 && cy >= r.y0 && cy <= r.y1);
        if (enc) {
          const ovL = enc.x0 - b.x0;
          const ovR = b.x1 - enc.x1;
          const ovT = enc.y0 - b.y0;
          const ovB = b.y1 - enc.y1;
          const maxOv = Math.max(ovL, ovR, ovT, ovB);
          if (maxOv > 2.5) {
            rectOverflows.push({
              text: txt.slice(0, 70),
              maxOv: +maxOv.toFixed(1),
              ov: [+ovL.toFixed(1), +ovR.toFixed(1), +ovT.toFixed(1), +ovB.toFixed(1)],
              textBBox: [+b.x0.toFixed(1), +b.y0.toFixed(1), +b.x1.toFixed(1), +b.y1.toFixed(1)],
              rectBBox: [+enc.x0.toFixed(1), +enc.y0.toFixed(1), +enc.x1.toFixed(1), +enc.y1.toFixed(1)],
            });
          }
        }
      }

      for (let i = 0; i < textBoxes.length; i++) {
        for (let j = i + 1; j < textBoxes.length; j++) {
          const a = textBoxes[i], b = textBoxes[j];
          if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
          const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
          const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
          if (ox <= 2.0 || oy <= 2.0) continue;
          const minArea = Math.min(a.area, b.area);
          const ratio = minArea > 0 ? (ox * oy) / minArea : 0;
          if (ratio > 0.12) {
            textOverlaps.push({
              textA: a.text,
              textB: b.text,
              overlapPx: [+ox.toFixed(1), +oy.toFixed(1)],
              ratio: +ratio.toFixed(3),
            });
          }
        }
      }

      results.push({
        file,
        isArch,
        fontFloorPx: [fileMinFontPx, fileMinProseFontPx],
        textCount: textBoxes.length,
        minFontSize: minFontSize !== null ? +minFontSize.toFixed(2) : null,
        minFontText,
        outOfBounds,
        textOverlaps,
        rectOverflows,
        tinyTexts,
        circledDigits,
      });
    }
    return results;
  })()`;

    const res = await cdp.send("Runtime.evaluate", {
      expression: evalExpr,
      returnByValue: true,
    });
    cdp.close();
    cdp = null;

    const report = res.result.value;
    if (jsonOut) {
      writeFileSync(jsonOut, JSON.stringify(report, null, 2), "utf-8");
    }

    let totalBounds = 0;
    let totalOverlaps = 0;
    let totalRectOv = 0;
    let totalTiny = 0;
    let totalCircled = 0;
    let globalMinFs = null;
    let globalMinFile = null;
    for (const r of report) {
      totalBounds += r.outOfBounds.length;
      totalOverlaps += r.textOverlaps.length;
      totalRectOv += r.rectOverflows.length;
      totalTiny += r.tinyTexts.length;
      totalCircled += r.circledDigits.length;
      if (r.minFontSize !== null && (globalMinFs === null || r.minFontSize < globalMinFs)) {
        globalMinFs = r.minFontSize;
        globalMinFile = r.file;
      }
      if (
        r.outOfBounds.length ||
        r.textOverlaps.length ||
        r.rectOverflows.length ||
        r.tinyTexts.length ||
        r.circledDigits.length
      ) {
        console.log(
          `[ISSUE] ${r.file}: bounds=${r.outOfBounds.length}, overlaps=${r.textOverlaps.length}, rectOverflows=${r.rectOverflows.length}, tinyTexts=${r.tinyTexts.length}, circledDigits=${r.circledDigits.length}, minFontSize=${r.minFontSize ?? "n/a"}`
        );
        for (const b of r.outOfBounds) console.log("   OOB:", JSON.stringify(b));
        for (const o of r.textOverlaps) console.log("   OVL:", JSON.stringify(o));
        for (const rv of r.rectOverflows) console.log("   RECT:", JSON.stringify(rv));
        for (const tt of r.tinyTexts) console.log("   TINY:", JSON.stringify(tt));
        for (const cd of r.circledDigits) console.log("   CIRCLED:", JSON.stringify(cd));
      }
    }
    const minSummary = globalMinFs !== null ? `${globalMinFs.toFixed(2)}px (${globalMinFile})` : "n/a";
    console.log(
      `[SVG-CHROME-AUDIT] Checked ${report.length} SVGs (${label}): bounds=${totalBounds}, overlaps=${totalOverlaps}, rectOverflows=${totalRectOv}, tinyTexts=${totalTiny}, circledDigits=${totalCircled}, globalMinFs=${minSummary}`
    );
    process.exitCode =
      totalBounds > 0 ||
      totalOverlaps > 0 ||
      totalRectOv > 0 ||
      totalTiny > 0 ||
      totalCircled > 0
        ? 1
        : 0;
    return;
  } finally {
    if (cdp) {
      try { cdp.close(); } catch {}
    }
    try { proc.stdout?.destroy(); } catch {}
    try { proc.stderr?.destroy(); } catch {}
    if (proc && proc.pid) {
      if (process.platform !== "win32") {
        try { process.kill(-proc.pid, "SIGTERM"); } catch {}
        await delay(150);
        try { process.kill(-proc.pid, "SIGKILL"); } catch {}
      } else {
        try { proc.kill("SIGTERM"); } catch {}
        await delay(150);
        try { proc.kill("SIGKILL"); } catch {}
      }
    }
    try {
      rmSync(tmpDir, { recursive: true, force: true, maxRetries: 4 });
    } catch {}
  }
}

await main();
"""


def run_chrome_audit(
    svg_dir: Path,
    json_out: Path | None = None,
    *,
    min_font_px: float = DEFAULT_MIN_FONT_PX,
    min_prose_font_px: float = DEFAULT_MIN_PROSE_FONT_PX,
    arch_prefix: str = ARCH_SVG_PREFIX,
    arch_min_font_px: float = ARCH_MIN_FONT_PX,
    arch_min_prose_font_px: float = ARCH_MIN_PROSE_FONT_PX,
    check_circled_digits: bool = True,
    html_lang: str = "en",
    only: Sequence[str] | None = None,
    label: str | None = None,
) -> int:
    """Run headless Chrome ``getBBox()`` geometric & font-floor audit on ``svg_dir``.

    Legacy SVGs use ``min_font_px`` / ``min_prose_font_px`` (default ``8.0 / 8.5``).
    Architecture diagrams matching ``arch_prefix`` (default ``svg_arch_``) enforce the
    stricter ``arch_min_font_px`` / ``arch_min_prose_font_px`` floor (default ``9.0 / 9.5``).
    """
    resolved_dir = Path(svg_dir).resolve()
    config = {
        "svgDir": str(resolved_dir),
        "jsonOut": str(Path(json_out).resolve()) if json_out is not None else None,
        "minFontPx": float(min_font_px),
        "minProseFontPx": float(min_prose_font_px),
        "archPrefix": arch_prefix,
        "archMinFontPx": float(arch_min_font_px),
        "archMinProseFontPx": float(arch_min_prose_font_px),
        "checkCircledDigits": bool(check_circled_digits),
        "htmlLang": html_lang,
        "only": [tok.strip() for tok in (only or ()) if tok and tok.strip()],
        "label": label or str(svg_dir),
    }
    with tempfile.TemporaryDirectory(prefix="svg_chrome_audit_") as td:
        td_path = Path(td)
        script_path = td_path / "audit.mjs"
        config_path = td_path / "config.json"
        script_path.write_text(CHROME_AUDIT_JS, encoding="utf-8")
        config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(["node", str(script_path), str(config_path)], check=False)
        return proc.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("svg_dir", type=Path, help="Directory containing *.svg files to audit.")
    parser.add_argument(
        "--lang",
        choices=("zh", "en"),
        default="en",
        help="Document language hint; 'zh' sets html lang='zh-CN' and allows legacy circled step digits (default: en).",
    )
    parser.add_argument("--audit-json", type=Path, default=None, help="Optional JSON report output path.")
    parser.add_argument(
        "--min-font-px",
        type=float,
        default=DEFAULT_MIN_FONT_PX,
        help=f"Minimum effective SVG font-size in px for legacy SVGs (default: {DEFAULT_MIN_FONT_PX}).",
    )
    parser.add_argument(
        "--min-prose-font-px",
        type=float,
        default=DEFAULT_MIN_PROSE_FONT_PX,
        help=f"Minimum effective SVG font-size in px for legacy prose >=24 chars (default: {DEFAULT_MIN_PROSE_FONT_PX}).",
    )
    parser.add_argument(
        "--arch-min-font-px",
        type=float,
        default=ARCH_MIN_FONT_PX,
        help=f"Minimum effective SVG font-size in px for svg_arch_*.svg (default: {ARCH_MIN_FONT_PX}).",
    )
    parser.add_argument(
        "--arch-min-prose-font-px",
        type=float,
        default=ARCH_MIN_PROSE_FONT_PX,
        help=f"Minimum effective SVG font-size in px for svg_arch_*.svg prose >=24 chars (default: {ARCH_MIN_PROSE_FONT_PX}).",
    )
    parser.add_argument(
        "--forbid-circled-digits",
        action="store_true",
        default=None,
        help="Explicitly forbid circled digits U+2460..U+2473 even when --lang zh.",
    )
    parser.add_argument("--only", type=str, default="", help="Comma-separated SVG filename substrings.")
    args = parser.parse_args(argv)

    check_circled = (args.lang == "en") if args.forbid_circled_digits is None else bool(args.forbid_circled_digits)
    html_lang = "zh-CN" if args.lang == "zh" else "en"
    only_tokens = [t.strip() for t in args.only.split(",") if t.strip()] if args.only else None

    return run_chrome_audit(
        args.svg_dir,
        args.audit_json,
        min_font_px=args.min_font_px,
        min_prose_font_px=args.min_prose_font_px,
        arch_min_font_px=args.arch_min_font_px,
        arch_min_prose_font_px=args.arch_min_prose_font_px,
        check_circled_digits=check_circled,
        html_lang=html_lang,
        only=only_tokens,
    )


if __name__ == "__main__":
    raise SystemExit(main())
