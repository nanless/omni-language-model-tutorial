#!/usr/bin/env node
/**
 * 零第三方依赖真实浏览器 CDP 自动化验收脚本（Node 22+ 原生 fetch & WebSocket）。
 *
 * 用法：
 *   node scripts/verify_site_browser.mjs \
 *     --url http://127.0.0.1:8877/site/index.html \
 *     [--pages 00_overview.html,00_math-foundations.html] \
 *     [--wav /codes/chapters/ch00/audio/ch00_alias_clean_16k.wav] \
 *     [--screenshots-dir /tmp/omni-screenshots] \
 *     [--json-out /tmp/omni-cdp-report.json]
 *
 * 覆盖核心断言（对应总规划第 7.2 节 & R14-06 §4）：
 *   1. HTTP 206 Partial Content（.wav + 非空 .ogg：bytes=0-1023 / 1024- / -512 字节级 SHA-256 核对 + 越界 416 + 路径穿越 403）
 *   2. Runtime.exceptionThrown / console.error / Log.entryAdded / Network.loadingFailed / HTTP >=400 / 外部 CDN 全零
 *   3. 1440x900、1280x800、390x844 三视口根页面及宽表零横向溢出（scrollWidth <= innerWidth + 2）及可选关键页截图
 *   4. 可见内联 <svg> getBBox() 越界与文本两两重叠扫描 + 外链 SVG <img> 完整性检查
 *   5. 可见正文裸露 Markdown（`**...**` / `` `...` ``）与尖括号吞字（HTMLUnknownElement）检测
 *   6. 非表单 <button> 必含 type="button"、隐藏元素零残留 [aria-modal="true"]、<details> 锚点自动展开、搜索弹窗弹出与关闭
 *   7. 输出 JSON + 终端中文汇总报告，全绿 exit 0，任一硬断言失败 exit 1
 */

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import http from "node:http";
import https from "node:https";
import net from "node:net";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const DEFAULT_VIEWPORTS = [
  { width: 1440, height: 900 },
  { width: 1280, height: 800 },
  { width: 390, height: 844 },
];

const REPO_ROOT_URL = new URL("../", import.meta.url);
const REAL_BENCH_MANIFEST_REL = "assets/audio/real_bench/MANIFEST_REAL.json";

const FALLBACK_WAV_CANDIDATES = [
  "/codes/chapters/ch00/audio/ch00_alias_clean_16k.wav",
  "/assets/audio/real_voice/rv_001_20.wav",
  "/codes/chapters/ch03/audio/ch03_chunk_hard_click.wav",
];

function printHelp() {
  console.log(`用法:
  node scripts/verify_site_browser.mjs --url <入口URL> [选项]

必需参数:
  --url <url>                 待验收站点入口 URL（如 http://127.0.0.1:8877/site/index.html）

可选参数:
  --pages <p1,p2,...>         附加待验页面（逗号分隔，可重复传入；支持相对路径、根路径或完整 URL）
  --wav <path-or-url>         用于 HTTP 206 验收的 .wav 路径或 URL（默认自动探测页面音频或仓库常见 WAV）
  --skip-http206              跳过 HTTP 206 / 416 / 403 服务端检查（默认强制执行）
  --strict-favicon            将浏览器隐式请求的 /favicon.ico 404 也视为硬失败（默认归入 warnings）
  --screenshots-dir <dir>     保存各页面在各视口下的 PNG 截图目录
  --viewports <wxh,wxh>       自定义视口列表（默认 1440x900,1280x800,390x844）
  --json-out <file>           将完整 JSON 报告写入指定文件
  --json-only                 仅在标准输出打印 JSON 报告
  --timeout-ms <ms>           单步 CDP/页面加载超时毫秒数（默认 30000）
  --cdp-port <port>           指定 Chrome 远程调试端口（默认自动分配空闲端口）
  --chrome-bin <path>         指定 Chrome/Chromium 可执行文件路径（默认 CHROME_BIN 或本机常见路径）
  -h, --help                  显示本帮助信息`);
}

function parseArgs(argv) {
  const opts = {
    url: "",
    pages: [],
    wav: "",
    skipHttp206: false,
    strictFavicon: false,
    screenshotsDir: "",
    viewports: [...DEFAULT_VIEWPORTS],
    jsonOut: "",
    jsonOnly: false,
    timeoutMs: 30000,
    cdpPort: 0,
    chromeBin: "",
    help: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) {
        throw new Error(`参数 ${arg} 缺少取值`);
      }
      return argv[++i];
    };

    if (arg === "-h" || arg === "--help") {
      opts.help = true;
    } else if (arg === "--url") {
      opts.url = next();
    } else if (arg.startsWith("--url=")) {
      opts.url = arg.slice("--url=".length);
    } else if (arg === "--pages") {
      opts.pages.push(...next().split(",").map(s => s.trim()).filter(Boolean));
    } else if (arg.startsWith("--pages=")) {
      opts.pages.push(...arg.slice("--pages=".length).split(",").map(s => s.trim()).filter(Boolean));
    } else if (arg === "--wav") {
      opts.wav = next();
    } else if (arg.startsWith("--wav=")) {
      opts.wav = arg.slice("--wav=".length);
    } else if (arg === "--skip-http206") {
      opts.skipHttp206 = true;
    } else if (arg === "--strict-favicon") {
      opts.strictFavicon = true;
    } else if (arg === "--screenshots-dir") {
      opts.screenshotsDir = next();
    } else if (arg.startsWith("--screenshots-dir=")) {
      opts.screenshotsDir = arg.slice("--screenshots-dir=".length);
    } else if (arg === "--viewports") {
      opts.viewports = parseViewports(next());
    } else if (arg.startsWith("--viewports=")) {
      opts.viewports = parseViewports(arg.slice("--viewports=".length));
    } else if (arg === "--json-out") {
      opts.jsonOut = next();
    } else if (arg.startsWith("--json-out=")) {
      opts.jsonOut = arg.slice("--json-out=".length);
    } else if (arg === "--json-only") {
      opts.jsonOnly = true;
    } else if (arg === "--timeout-ms") {
      opts.timeoutMs = Number(next());
    } else if (arg.startsWith("--timeout-ms=")) {
      opts.timeoutMs = Number(arg.slice("--timeout-ms=".length));
    } else if (arg === "--cdp-port") {
      opts.cdpPort = Number(next());
    } else if (arg.startsWith("--cdp-port=")) {
      opts.cdpPort = Number(arg.slice("--cdp-port=".length));
    } else if (arg === "--chrome-bin") {
      opts.chromeBin = next();
    } else if (arg.startsWith("--chrome-bin=")) {
      opts.chromeBin = arg.slice("--chrome-bin=".length);
    } else {
      throw new Error(`未知参数: ${arg}`);
    }
  }

  if (!opts.help) {
    if (!opts.url) {
      throw new Error("必须指定 --url 参数，例如 --url http://127.0.0.1:8877/site/index.html");
    }
    if (!Number.isFinite(opts.timeoutMs) || opts.timeoutMs < 1000) {
      throw new Error("--timeout-ms 必须为 >= 1000 的有效数字");
    }
  }
  return opts;
}

function parseViewports(raw) {
  const list = raw.split(",").map(s => s.trim()).filter(Boolean).map(token => {
    const m = /^(\d+)[xX×](\d+)$/.exec(token);
    if (!m) throw new Error(`无效视口格式: ${token}（应为如 1440x900）`);
    return { width: Number(m[1]), height: Number(m[2]) };
  });
  if (list.length === 0) throw new Error("--viewports 不能为空");
  return list;
}

function findChromeBinary(explicitPath) {
  const winRoots = [
    process.env.PROGRAMFILES || "C:\\Program Files",
    process.env["PROGRAMFILES(X86)"] || "C:\\Program Files (x86)",
    process.env.LOCALAPPDATA || "",
  ].filter(Boolean);
  const winCandidates = process.platform === "win32"
    ? winRoots.flatMap(root => [
        join(root, "Google", "Chrome", "Application", "chrome.exe"),
        join(root, "Chromium", "Application", "chrome.exe"),
        join(root, "Microsoft", "Edge", "Application", "msedge.exe"),
      ])
    : [];
  const candidates = [
    explicitPath,
    process.env.CHROME_BIN,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    ...winCandidates,
  ].filter(Boolean);
  for (const bin of candidates) {
    if (existsSync(bin)) return bin;
  }
  throw new Error("未找到本机 Chrome/Chromium 可执行文件，请设置 CHROME_BIN 或传入 --chrome-bin。");
}

function sha256Hex(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

async function getFreePort() {
  return new Promise((resolvePort, reject) => {
    const server = net.createServer();
    server.unref();
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      server.close(err => (err ? reject(err) : resolvePort(port)));
    });
  });
}

function resolvePageUrls(entryUrl, extraPages) {
  const base = new URL(entryUrl);
  const seen = new Set([base.href]);
  const urls = [base.href];
  for (const item of extraPages) {
    const u = new URL(item, base).href;
    if (!seen.has(u)) {
      seen.add(u);
      urls.push(u);
    }
  }
  return urls;
}

function pageSlug(urlStr, index) {
  const u = new URL(urlStr);
  const raw = (u.pathname.replace(/^\/+|\/+$/g, "") || "index")
    .replace(/[^A-Za-z0-9._-]+/g, "_")
    .replace(/\.html?$/i, "");
  return `${String(index + 1).padStart(2, "0")}_${raw || "page"}`;
}

/**
 * 发送未经过 WHATWG URL 路径规范化的原始 HTTP/HTTPS 请求，用于验证服务端是否正确拦截 /../../etc/passwd。
 */
function rawHttpRequest(originUrl, rawPath, timeoutMs) {
  const parsed = new URL(originUrl);
  const mod = parsed.protocol === "https:" ? https : http;
  const port = parsed.port ? Number(parsed.port) : (parsed.protocol === "https:" ? 443 : 80);

  return new Promise((resolveReq, reject) => {
    const req = mod.request(
      {
        hostname: parsed.hostname,
        port,
        method: "GET",
        path: rawPath,
        headers: { Host: parsed.host, Connection: "close" },
        timeout: timeoutMs,
      },
      res => {
        const chunks = [];
        res.on("data", c => chunks.push(c));
        res.on("end", () => {
          resolveReq({
            status: res.statusCode ?? 0,
            headers: res.headers,
            bytes: Buffer.concat(chunks).length,
          });
        });
      },
    );
    req.on("timeout", () => {
      req.destroy(new Error(`原始 HTTP 请求超时 (${rawPath})`));
    });
    req.on("error", reject);
    req.end();
  });
}

/**
 * 从页面发现的 .ogg 与 assets/audio/real_bench/MANIFEST_REAL.json 收集候选 .ogg 并验证 HTTP 206。
 * 若为空骨架态（无非空 .ogg），优雅跳过并返回 passed: true。
 */
async function verifyOggHttp206(entryUrl, discoveredOggUrls, timeoutMs) {
  const base = new URL(entryUrl);
  const candidates = [];
  for (const u of discoveredOggUrls || []) {
    if (u && !candidates.includes(u)) candidates.push(u);
  }

  const collectFromManifestObj = obj => {
    const clips = Array.isArray(obj?.clips) ? obj.clips : [];
    for (const clip of clips) {
      const rel = String(clip?.path || clip?.file || "").trim();
      if (!rel || !/\.ogg(?:[?#]|$)/i.test(rel)) continue;
      const normalized = rel.startsWith("/") ? rel : "/" + rel.replace(/^\.?\//, "");
      const url = new URL(normalized, base.origin).href;
      if (!candidates.includes(url)) candidates.push(url);
    }
  };

  // 优先读取本地仓库 MANIFEST_REAL.json，再回退到服务端同路径
  try {
    const localManifestPath = new URL(REAL_BENCH_MANIFEST_REL, REPO_ROOT_URL);
    if (existsSync(localManifestPath)) {
      collectFromManifestObj(JSON.parse(readFileSync(localManifestPath, "utf8")));
    }
  } catch {
    // ignore malformed local manifest and try remote
  }
  if (candidates.length === 0) {
    try {
      const remoteUrl = new URL("/" + REAL_BENCH_MANIFEST_REL, base.origin).href;
      const resp = await fetch(remoteUrl, { signal: AbortSignal.timeout(timeoutMs) });
      if (resp.ok) {
        collectFromManifestObj(await resp.json());
      }
    } catch {
      // ignore if manifest not served
    }
  }

  if (candidates.length === 0) {
    return {
      status: "skipped_empty_manifest",
      passed: true,
      oggUrl: "",
      totalBytes: 0,
      checks: {},
      failures: [],
    };
  }

  const result = {
    status: "checked",
    passed: false,
    oggUrl: "",
    totalBytes: 0,
    checks: {},
    failures: [],
  };

  let fullResp = null;
  let fullBuf = null;
  for (const cand of candidates) {
    try {
      const resp = await fetch(cand, { signal: AbortSignal.timeout(timeoutMs) });
      if (resp.status === 200) {
        const arr = new Uint8Array(await resp.arrayBuffer());
        if (arr.length > 0) {
          fullResp = resp;
          fullBuf = Buffer.from(arr);
          result.oggUrl = cand;
          break;
        }
      }
    } catch {
      // try next candidate
    }
  }

  if (!fullResp || !fullBuf) {
    result.failures.push(`未能从服务获取可用非空 .ogg 文件（已尝试: ${candidates.slice(0, 5).join(", ")}）`);
    return result;
  }

  const total = fullBuf.length;
  result.totalBytes = total;
  result.checks.fullGet = {
    status: fullResp.status,
    contentType: fullResp.headers.get("content-type") || "",
    acceptRanges: fullResp.headers.get("accept-ranges") || "",
    bytes: total,
    sha256: sha256Hex(fullBuf),
    ok: fullResp.status === 200 && total > 0,
  };

  async function checkRange(name, rangeHeader, expectedStart, expectedEnd) {
    const resp = await fetch(result.oggUrl, {
      headers: { Range: rangeHeader },
      signal: AbortSignal.timeout(timeoutMs),
    });
    const body = Buffer.from(new Uint8Array(await resp.arrayBuffer()));
    const expectedSlice = fullBuf.subarray(expectedStart, expectedEnd + 1);
    const expectedContentRange = `bytes ${expectedStart}-${expectedEnd}/${total}`;
    const actualContentRange = (resp.headers.get("content-range") || "").trim();
    const expectedHash = sha256Hex(expectedSlice);
    const actualHash = sha256Hex(body);
    const ok =
      resp.status === 206 &&
      actualContentRange === expectedContentRange &&
      body.length === expectedSlice.length &&
      actualHash === expectedHash;

    result.checks[name] = {
      range: rangeHeader,
      status: resp.status,
      contentRange: actualContentRange,
      expectedContentRange,
      bytes: body.length,
      expectedBytes: expectedSlice.length,
      sha256Match: actualHash === expectedHash,
      ok,
    };
    if (!ok) {
      result.failures.push(
        `OGG Range(${rangeHeader}) 失败: status=${resp.status} (期望 206), content-range="${actualContentRange}" (期望 "${expectedContentRange}"), bytes=${body.length}/${expectedSlice.length}, sha256Match=${actualHash === expectedHash}`,
      );
    }
  }

  const headEnd = Math.min(1023, total - 1);
  await checkRange("head0", `bytes=0-${headEnd}`, 0, headEnd);
  if (total > 1024) {
    await checkRange("tailFrom1024", "bytes=1024-", 1024, total - 1);
  }
  if (total >= 512) {
    await checkRange("suffix512", "bytes=-512", total - 512, total - 1);
  }

  // 越界 Range -> 416
  {
    const oobRange = `bytes=${total + 1000}-${total + 2000}`;
    const resp = await fetch(result.oggUrl, {
      headers: { Range: oobRange },
      signal: AbortSignal.timeout(timeoutMs),
    });
    await resp.arrayBuffer();
    const ok = resp.status === 416;
    result.checks.outOfBounds416 = {
      range: oobRange,
      status: resp.status,
      contentRange: resp.headers.get("content-range") || "",
      ok,
    };
    if (!ok) {
      result.failures.push(`OGG 越界 Range(${oobRange}) 返回 ${resp.status}，期望 416`);
    }
  }

  result.passed = result.failures.length === 0;
  return result;
}

/**
 * 断言 1：HTTP 206 Partial Content（.wav + 非空 .ogg）、416 越界与 403 路径穿越验证。
 */
async function verifyHttp206AndSecurity(entryUrl, explicitWav, discoveredWavUrls, discoveredOggUrls, timeoutMs) {
  const base = new URL(entryUrl);
  const result = {
    passed: false,
    wavUrl: "",
    totalBytes: 0,
    checks: {},
    failures: [],
  };

  // 选择待验 WAV：显式 --wav > 页面实测音频 > 默认仓库候选
  const candidates = [];
  if (explicitWav) {
    candidates.push(new URL(explicitWav, base).href);
  }
  for (const u of discoveredWavUrls) {
    if (!candidates.includes(u)) candidates.push(u);
  }
  for (const rel of FALLBACK_WAV_CANDIDATES) {
    const u = new URL(rel, base.origin).href;
    if (!candidates.includes(u)) candidates.push(u);
  }

  let fullResp = null;
  let fullBuf = null;
  for (const cand of candidates) {
    try {
      const resp = await fetch(cand, { signal: AbortSignal.timeout(timeoutMs) });
      if (resp.status === 200) {
        const arr = new Uint8Array(await resp.arrayBuffer());
        if (arr.length > 1024) {
          fullResp = resp;
          fullBuf = Buffer.from(arr);
          result.wavUrl = cand;
          break;
        }
      }
    } catch {
      // 尝试下一个候选 WAV
    }
  }

  if (!fullResp || !fullBuf) {
    result.failures.push(
      `未能从服务获取可用 .wav 文件（已尝试: ${candidates.slice(0, 5).join(", ")}）`,
    );
    return result;
  }

  const total = fullBuf.length;
  result.totalBytes = total;
  result.checks.fullGet = {
    status: fullResp.status,
    acceptRanges: fullResp.headers.get("accept-ranges") || "",
    bytes: total,
    sha256: sha256Hex(fullBuf),
    ok: fullResp.status === 200 && total > 1024,
  };

  async function checkRange(name, rangeHeader, expectedStart, expectedEnd) {
    const resp = await fetch(result.wavUrl, {
      headers: { Range: rangeHeader },
      signal: AbortSignal.timeout(timeoutMs),
    });
    const body = Buffer.from(new Uint8Array(await resp.arrayBuffer()));
    const expectedSlice = fullBuf.subarray(expectedStart, expectedEnd + 1);
    const expectedContentRange = `bytes ${expectedStart}-${expectedEnd}/${total}`;
    const actualContentRange = (resp.headers.get("content-range") || "").trim();
    const expectedHash = sha256Hex(expectedSlice);
    const actualHash = sha256Hex(body);

    const ok =
      resp.status === 206 &&
      actualContentRange === expectedContentRange &&
      body.length === expectedSlice.length &&
      actualHash === expectedHash;

    result.checks[name] = {
      range: rangeHeader,
      status: resp.status,
      contentRange: actualContentRange,
      expectedContentRange,
      bytes: body.length,
      expectedBytes: expectedSlice.length,
      sha256Match: actualHash === expectedHash,
      ok,
    };
    if (!ok) {
      result.failures.push(
        `Range(${rangeHeader}) 失败: status=${resp.status} (期望 206), content-range="${actualContentRange}" (期望 "${expectedContentRange}"), bytes=${body.length}/${expectedSlice.length}, sha256Match=${actualHash === expectedHash}`,
      );
    }
  }

  await checkRange("head0_1023", "bytes=0-1023", 0, 1023);
  await checkRange("tailFrom1024", "bytes=1024-", 1024, total - 1);
  await checkRange("suffix512", "bytes=-512", total - 512, total - 1);

  // 越界 Range -> 416
  {
    const oobRange = `bytes=${total + 1000}-${total + 2000}`;
    const resp = await fetch(result.wavUrl, {
      headers: { Range: oobRange },
      signal: AbortSignal.timeout(timeoutMs),
    });
    await resp.arrayBuffer();
    const ok = resp.status === 416;
    result.checks.outOfBounds416 = {
      range: oobRange,
      status: resp.status,
      contentRange: resp.headers.get("content-range") || "",
      ok,
    };
    if (!ok) {
      result.failures.push(`越界 Range(${oobRange}) 返回 ${resp.status}，期望 416`);
    }
  }

  // 路径穿越 -> 403（原始未规范化路径 + 百分号编码路径均校验）
  const traversalPaths = ["/../../etc/passwd", "/%2e%2e/%2e%2e/etc/passwd"];
  result.checks.pathTraversal403 = [];
  for (const rawPath of traversalPaths) {
    try {
      const res = await rawHttpRequest(base.origin, rawPath, timeoutMs);
      const ok = res.status === 403;
      result.checks.pathTraversal403.push({ path: rawPath, status: res.status, ok });
      if (!ok) {
        result.failures.push(`路径穿越请求 ${rawPath} 返回 HTTP ${res.status}，期望 403`);
      }
    } catch (err) {
      result.checks.pathTraversal403.push({ path: rawPath, error: String(err), ok: false });
      result.failures.push(`路径穿越请求 ${rawPath} 异常: ${err.message}`);
    }
  }

  result.ogg206 = await verifyOggHttp206(entryUrl, discoveredOggUrls, timeoutMs);
  if (!result.ogg206.passed) {
    result.failures.push(...result.ogg206.failures);
  }

  result.passed = result.failures.length === 0;
  return result;
}

/**
 * 基于 Node 22 原生 WebSocket 的轻量 CDP 客户端。
 */
class CdpClient {
  constructor(wsUrl, timeoutMs) {
    this.wsUrl = wsUrl;
    this.timeoutMs = timeoutMs;
    this.ws = null;
    this.nextId = 0;
    this.pending = new Map();
    this.listeners = new Set();
  }

  async connect() {
    if (typeof WebSocket !== "function") {
      throw new Error("当前 Node 运行时缺少全局 WebSocket，请使用 Node.js 22+。");
    }
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolveConn, rejectConn) => {
      const timer = setTimeout(() => rejectConn(new Error("连接 Chrome CDP WebSocket 超时")), this.timeoutMs);
      this.ws.addEventListener("open", () => {
        clearTimeout(timer);
        resolveConn();
      }, { once: true });
      this.ws.addEventListener("error", ev => {
        clearTimeout(timer);
        rejectConn(new Error(`CDP WebSocket 连接失败: ${ev?.message || "unknown"}`));
      }, { once: true });
    });

    this.ws.addEventListener("message", event => {
      const text = typeof event.data === "string" ? event.data : Buffer.from(event.data).toString("utf8");
      let msg;
      try {
        msg = JSON.parse(text);
      } catch {
        return;
      }
      if (typeof msg.id === "number" && this.pending.has(msg.id)) {
        const entry = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        clearTimeout(entry.timer);
        if (msg.error) {
          entry.reject(new Error(`${entry.method}: ${msg.error.message} (${msg.error.code})`));
        } else {
          entry.resolve(msg.result);
        }
        return;
      }
      if (msg.method) {
        for (const fn of this.listeners) {
          try {
            fn(msg);
          } catch {
            // 忽略单个监听异常，防止打断事件流
          }
        }
      }
    });

    this.ws.addEventListener("close", () => {
      for (const [id, entry] of this.pending.entries()) {
        clearTimeout(entry.timer);
        entry.reject(new Error(`CDP 连接已关闭，请求 ${entry.method} (#${id}) 中止`));
      }
      this.pending.clear();
    });
  }

  onEvent(handler) {
    this.listeners.add(handler);
    return () => this.listeners.delete(handler);
  }

  send(method, params = {}, sessionId = undefined) {
    return new Promise((resolveCmd, rejectCmd) => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
        rejectCmd(new Error(`CDP WebSocket 未打开，无法发送 ${method}`));
        return;
      }
      const id = ++this.nextId;
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectCmd(new Error(`CDP 调用 ${method} 超时 (${this.timeoutMs} ms)`));
      }, this.timeoutMs);
      this.pending.set(id, { resolve: resolveCmd, reject: rejectCmd, timer, method });
      const payload = sessionId ? { id, method, params, sessionId } : { id, method, params };
      this.ws.send(JSON.stringify(payload));
    });
  }

  close() {
    try {
      this.ws?.close();
    } catch {
      // ignore
    }
  }
}

async function launchChrome(chromeBin, port, profileDir, timeoutMs) {
  const ownGroup = process.platform !== "win32";
  const args = [
    "--headless=new",
    `--remote-debugging-port=${port}`,
    "--remote-debugging-address=127.0.0.1",
    `--user-data-dir=${profileDir}`,
    "--mute-audio",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-background-networking",
    "--disable-sync",
    "--disable-component-update",
    "--disable-popup-blocking",
    "--renderer-process-limit=2",
    "about:blank",
  ];

  const proc = spawn(chromeBin, args, {
    detached: ownGroup,
    stdio: ["ignore", "ignore", "pipe"],
  });

  let stderrTail = "";
  proc.stderr.setEncoding("utf8").on("data", chunk => {
    stderrTail = (stderrTail + chunk).slice(-2000);
  });

  const versionUrl = `http://127.0.0.1:${port}/json/version`;
  const deadline = Date.now() + timeoutMs;
  let versionInfo = null;

  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`Chrome 提前退出 (code=${proc.exitCode}): ${stderrTail}`);
    }
    try {
      const resp = await fetch(versionUrl, { signal: AbortSignal.timeout(1000) });
      if (resp.ok) {
        versionInfo = await resp.json();
        if (versionInfo?.webSocketDebuggerUrl) break;
      }
    } catch {
      // 等待 Chrome 调试端口就绪
    }
    await delay(100);
  }

  if (!versionInfo?.webSocketDebuggerUrl) {
    throw new Error(`等待 Chrome CDP 端口 ${port} 就绪超时: ${stderrTail}`);
  }

  return { proc, ownGroup, versionInfo };
}

async function shutdownChrome(cdp, chromeHandle, profileDir) {
  try {
    await cdp?.send("Browser.close");
  } catch {
    // ignore
  }
  cdp?.close();

  if (chromeHandle?.proc && chromeHandle.proc.exitCode === null && !chromeHandle.proc.signalCode) {
    const exited = new Promise(r => chromeHandle.proc.once("exit", r));
    await Promise.race([exited, delay(3000)]);
    if (chromeHandle.proc.exitCode === null) {
      try {
        chromeHandle.proc.kill("SIGTERM");
      } catch {
        // ignore
      }
      await Promise.race([exited, delay(2000)]);
    }
    if (chromeHandle.proc.exitCode === null) {
      try {
        chromeHandle.proc.kill("SIGKILL");
      } catch {
        // ignore
      }
    }
  }
  if (chromeHandle?.ownGroup && chromeHandle.proc?.pid) {
    try {
      process.kill(-chromeHandle.proc.pid, "SIGTERM");
    } catch (err) {
      if (err?.code !== "ESRCH") {
        // ignore secondary cleanup errors
      }
    }
  }
  if (profileDir) {
    try {
      rmSync(profileDir, { recursive: true, force: true, maxRetries: 4 });
    } catch {
      // ignore
    }
  }
}

/**
 * 浏览器端执行的 DOM 综合检查函数（以字符串化注入 Runtime.evaluate，零外部依赖）。
 */
function inspectDomInPage() {
  const isVisible = el => {
    if (!el || el.nodeType !== 1) return false;
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity || "1") === 0) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };

  const isInsideClosedDetailsBody = node => {
    let cur = node.nodeType === 1 ? node : node.parentElement;
    while (cur) {
      const parent = cur.parentElement;
      if (parent && parent.tagName === "DETAILS" && !parent.open && cur.tagName !== "SUMMARY") {
        return true;
      }
      cur = parent;
    }
    return false;
  };

  const describeEl = el => {
    if (!el || !el.tagName) return "(unknown)";
    let s = el.tagName.toLowerCase();
    if (el.id) s += "#" + el.id;
    const cls = typeof el.className === "string"
      ? el.className.trim().split(/\s+/).filter(Boolean).slice(0, 2)
      : [];
    if (cls.length) s += "." + cls.join(".");
    return s;
  };

  // 1. 收集页面引用的音频链接（辅助 HTTP 206 自动发现 .wav 与 .ogg）
  const audioSrcs = [];
  const oggSrcs = [];
  for (const el of document.querySelectorAll("audio[src], audio source[src]")) {
    const raw = el.getAttribute("src");
    if (!raw) continue;
    try {
      const absUrl = new URL(raw, location.href).href;
      if (/\.wav(?:[?#]|$)/i.test(raw)) {
        audioSrcs.push(absUrl);
      } else if (/\.ogg(?:[?#]|$)/i.test(raw)) {
        oggSrcs.push(absUrl);
      }
    } catch {
      // ignore
    }
  }

  // 2. 扫描内联 <svg>（排除 MathJax 数学公式与 <= 28px 装饰小图标）与外链 SVG <img>
  const svgReport = {
    inlineChecked: 0,
    externalImgChecked: 0,
    outOfBounds: [],
    textOverlaps: [],
    brokenExternalSvgs: [],
  };

  for (const svg of document.querySelectorAll("svg")) {
    if (svg.closest("mjx-container, .MathJax, .omni-search-backdrop")) continue;
    if (!isVisible(svg) || isInsideClosedDetailsBody(svg)) continue;
    const svgRect = svg.getBoundingClientRect();
    if (svgRect.width <= 28 && svgRect.height <= 28) continue;

    svgReport.inlineChecked += 1;
    const svgLabel = describeEl(svg);
    const vb = svg.viewBox && svg.viewBox.baseVal && svg.viewBox.baseVal.width > 0 && svg.viewBox.baseVal.height > 0
      ? { x: svg.viewBox.baseVal.x, y: svg.viewBox.baseVal.y, w: svg.viewBox.baseVal.width, h: svg.viewBox.baseVal.height }
      : { x: 0, y: 0, w: svgRect.width, h: svgRect.height };

    const rootCtm = svg.getScreenCTM();
    const invRoot = rootCtm ? rootCtm.inverse() : null;
    const textBoxes = [];

    const isSvgNodeVisible = node => {
      let cur = node;
      while (cur && cur.nodeType === 1) {
        const st = getComputedStyle(cur);
        if (st.display === "none" || st.visibility === "hidden" || parseFloat(st.opacity || "1") === 0) {
          return false;
        }
        if (cur === svg) break;
        cur = cur.parentElement;
      }
      const r = node.getBoundingClientRect();
      return r.width > 0 && r.height > 0;
    };

    for (const t of svg.querySelectorAll("text")) {
      const txt = (t.textContent || "").replace(/\s+/g, " ").trim();
      if (!txt) continue;
      if (!isSvgNodeVisible(t)) continue;
      let bb;
      try {
        bb = t.getBBox();
      } catch {
        continue;
      }
      if (!bb || bb.width <= 0 || bb.height <= 0) continue;

      let x0 = bb.x, y0 = bb.y, x1 = bb.x + bb.width, y1 = bb.y + bb.height;
      const elCtm = t.getScreenCTM();
      if (invRoot && elCtm) {
        const m = invRoot.multiply(elCtm);
        const corners = [
          [bb.x, bb.y],
          [bb.x + bb.width, bb.y],
          [bb.x, bb.y + bb.height],
          [bb.x + bb.width, bb.y + bb.height],
        ].map(([cx, cy]) => [m.a * cx + m.c * cy + m.e, m.b * cx + m.d * cy + m.f]);
        x0 = Math.min(...corners.map(c => c[0]));
        x1 = Math.max(...corners.map(c => c[0]));
        y0 = Math.min(...corners.map(c => c[1]));
        y1 = Math.max(...corners.map(c => c[1]));
      }

      const tol = 2.0;
      if (x0 < vb.x - tol || y0 < vb.y - tol || x1 > vb.x + vb.w + tol || y1 > vb.y + vb.h + tol) {
        svgReport.outOfBounds.push({
          svg: svgLabel,
          text: txt.slice(0, 60),
          bbox: [Number(x0.toFixed(1)), Number(y0.toFixed(1)), Number(x1.toFixed(1)), Number(y1.toFixed(1))],
          viewBox: [Number(vb.x.toFixed(1)), Number(vb.y.toFixed(1)), Number(vb.w.toFixed(1)), Number(vb.h.toFixed(1))],
        });
      }
      textBoxes.push({ el: t, text: txt.slice(0, 60), x0, y0, x1, y1, area: (x1 - x0) * (y1 - y0) });
    }

    for (let i = 0; i < textBoxes.length; i++) {
      for (let j = i + 1; j < textBoxes.length; j++) {
        const a = textBoxes[i];
        const b = textBoxes[j];
        if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
        const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
        const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
        if (ox <= 2.0 || oy <= 2.0) continue;
        const minArea = Math.min(a.area, b.area);
        if (minArea > 0 && (ox * oy) / minArea > 0.12) {
          svgReport.textOverlaps.push({
            svg: svgLabel,
            textA: a.text,
            textB: b.text,
            overlapPx: [Number(ox.toFixed(1)), Number(oy.toFixed(1))],
          });
        }
      }
    }
  }

  for (const img of document.querySelectorAll("img[src]")) {
    const src = img.getAttribute("src") || "";
    if (!/\.svg(?:[?#]|$)/i.test(src)) continue;
    if (!isVisible(img) || isInsideClosedDetailsBody(img)) continue;
    svgReport.externalImgChecked += 1;
    if (!img.complete || img.naturalWidth === 0 || img.naturalHeight === 0) {
      svgReport.brokenExternalSvgs.push({
        src,
        complete: img.complete,
        naturalWidth: img.naturalWidth,
        naturalHeight: img.naturalHeight,
      });
    }
  }

  // 3. 可见正文裸露 Markdown（`**...**` / `` `...` ``）与尖括号吞字（HTMLUnknownElement）检测
  const textQuality = {
    rawMarkdownFindings: [],
    swallowedAngleBrackets: [],
  };

  const skipSelector = "script, style, noscript, template, code, pre, kbd, samp, textarea, input, mjx-container, svg, math, .MathJax, .hljs, .omni-search-backdrop";
  const proseRoot = document.querySelector("main, article, .content, .page-body") || document.body;

  if (proseRoot) {
    const walker = document.createTreeWalker(proseRoot, NodeFilter.SHOW_TEXT);
    const boldRe = /\*\*[^\s*][^*\n]{0,80}[^\s*]\*\*/;
    const codeRe = /`[^`\n]{1,60}`/;
    let node;
    while ((node = walker.nextNode())) {
      const parent = node.parentElement;
      if (!parent) continue;
      if (parent.closest(skipSelector)) continue;
      if (!isVisible(parent) || isInsideClosedDetailsBody(parent)) continue;
      const val = node.nodeValue || "";
      if (!val.includes("**") && !val.includes("`")) continue;
      const boldHit = boldRe.exec(val);
      if (boldHit) {
        textQuality.rawMarkdownFindings.push({
          kind: "raw_bold",
          snippet: boldHit[0].slice(0, 80),
          parent: describeEl(parent),
        });
      }
      const codeHit = codeRe.exec(val);
      if (codeHit) {
        textQuality.rawMarkdownFindings.push({
          kind: "raw_backtick",
          snippet: codeHit[0].slice(0, 80),
          parent: describeEl(parent),
        });
      }
    }

    // 检测未转义尖括号（如 <BOS>, <EOS>, <think>, <pad>）被 HTML 解析器吃掉形成的 HTMLUnknownElement
    for (const el of proseRoot.querySelectorAll("*")) {
      if (el.closest("svg, math, mjx-container, template")) continue;
      const tag = el.tagName || "";
      if (tag.includes("-")) continue; // 合法自定义元素必含连字符
      if (el instanceof HTMLUnknownElement) {
        textQuality.swallowedAngleBrackets.push({
          tag: tag.toLowerCase(),
          parent: describeEl(el.parentElement),
          outerPreview: (el.outerHTML || "").slice(0, 80),
        });
      }
    }
  }

  // 4. 非表单 <button> 必须显式包含 type="button"
  const buttonAudit = {
    totalChecked: 0,
    missingOrInvalidType: [],
  };
  for (const btn of document.querySelectorAll("button")) {
    if (btn.closest(".omni-search-backdrop")) continue;
    buttonAudit.totalChecked += 1;
    const inForm = Boolean(btn.closest("form"));
    const rawType = btn.getAttribute("type");
    const normType = (rawType || "").trim().toLowerCase();
    if (!inForm) {
      if (normType !== "button") {
        buttonAudit.missingOrInvalidType.push({
          selector: describeEl(btn),
          typeAttr: rawType,
          text: (btn.textContent || "").replace(/\s+/g, " ").trim().slice(0, 40),
        });
      }
    } else if (rawType === null) {
      buttonAudit.missingOrInvalidType.push({
        selector: describeEl(btn),
        typeAttr: null,
        inForm: true,
        text: (btn.textContent || "").replace(/\s+/g, " ").trim().slice(0, 40),
      });
    }
  }

  // 5. 无障碍断言：扫描页面所有隐藏元素（hidden、display:none、visibility:hidden 或 aria-hidden="true"）内不得残留 [aria-modal="true"]
  const ariaModalAudit = {
    totalAriaModalFound: 0,
    hiddenAriaModalViolations: [],
  };
  for (const modalEl of document.querySelectorAll('[aria-modal="true"]')) {
    ariaModalAudit.totalAriaModalFound += 1;
    let cur = modalEl;
    let hiddenReason = "";
    let hiddenAnchor = "";
    while (cur && cur.nodeType === 1) {
      const st = getComputedStyle(cur);
      if (cur.hidden || cur.hasAttribute("hidden")) {
        hiddenReason = "hidden";
        hiddenAnchor = describeEl(cur);
        break;
      }
      if (st.display === "none") {
        hiddenReason = "display:none";
        hiddenAnchor = describeEl(cur);
        break;
      }
      if (st.visibility === "hidden") {
        hiddenReason = "visibility:hidden";
        hiddenAnchor = describeEl(cur);
        break;
      }
      if (cur.getAttribute("aria-hidden") === "true") {
        hiddenReason = 'aria-hidden="true"';
        hiddenAnchor = describeEl(cur);
        break;
      }
      cur = cur.parentElement;
    }
    if (hiddenReason) {
      ariaModalAudit.hiddenAriaModalViolations.push({
        selector: describeEl(modalEl),
        reason: hiddenReason,
        hiddenContainer: hiddenAnchor,
      });
    }
  }

  return {
    title: document.title,
    audioSrcs: [...new Set(audioSrcs)],
    oggSrcs: [...new Set(oggSrcs)],
    svgReport,
    textQuality,
    buttonAudit,
    ariaModalAudit,
    hasSearchButton: Boolean(document.querySelector("[data-open-omni-search], .topnav-search-btn, #searchBtn")),
  };
}

/**
 * 在浏览器内测试当前视口根页面与宽表横向溢出情况。
 */
function inspectViewportOverflow() {
  const docEl = document.documentElement;
  const scrollWidth = docEl.scrollWidth;
  const innerWidth = window.innerWidth;
  const overflowPx = scrollWidth - innerWidth;
  const offenders = [];
  const tableOverflowOffenders = [];

  if (overflowPx > 2) {
    for (const el of document.querySelectorAll("body *")) {
      const style = getComputedStyle(el);
      if (style.display === "none" || style.visibility === "hidden") continue;
      const r = el.getBoundingClientRect();
      if (r.right > innerWidth + 2 && r.width > 0 && r.height > 0) {
        let label = el.tagName.toLowerCase();
        if (el.id) label += "#" + el.id;
        offenders.push({
          element: label,
          right: Number(r.right.toFixed(1)),
          width: Number(r.width.toFixed(1)),
        });
        if (offenders.length >= 8) break;
      }
    }
  }

  // 宽表溢出专项检测：可见 <table> 若未置于可横向滚动裁剪容器内且超出视口右边界，则报溢出
  for (const tbl of document.querySelectorAll("table")) {
    const st = getComputedStyle(tbl);
    if (st.display === "none" || st.visibility === "hidden") continue;
    const tr = tbl.getBoundingClientRect();
    if (tr.width <= 0 || tr.height <= 0) continue;

    // 检查是否存在合法水平滚动祖先容器（overflow-x: auto|scroll|hidden|clip）
    let scroller = null;
    let cur = tbl.parentElement;
    while (cur && cur !== document.body && cur !== docEl) {
      const cst = getComputedStyle(cur);
      if (cst.overflowX === "auto" || cst.overflowX === "scroll" || cst.overflowX === "hidden" || cst.overflowX === "clip") {
        scroller = cur;
        break;
      }
      cur = cur.parentElement;
    }

    if (scroller) {
      const sr = scroller.getBoundingClientRect();
      if (sr.right > innerWidth + 2) {
        tableOverflowOffenders.push({
          table: tbl.id ? `table#${tbl.id}` : "table",
          container: scroller.className ? `${scroller.tagName.toLowerCase()}.${String(scroller.className).trim().split(/\s+/)[0]}` : scroller.tagName.toLowerCase(),
          containerRight: Number(sr.right.toFixed(1)),
          innerWidth,
        });
      }
    } else if (tr.right > innerWidth + 2) {
      tableOverflowOffenders.push({
        table: tbl.id ? `table#${tbl.id}` : "table",
        container: "(unwrapped)",
        tableRight: Number(tr.right.toFixed(1)),
        tableScrollWidth: tbl.scrollWidth,
        innerWidth,
      });
    }
    if (tableOverflowOffenders.length >= 8) break;
  }

  return {
    innerWidth,
    innerHeight: window.innerHeight,
    scrollWidth,
    overflowPx,
    ok: scrollWidth <= innerWidth + 2 && tableOverflowOffenders.length === 0,
    offenders,
    tableOverflowOffenders,
  };
}

/**
 * 测试正文内 <details> 锚点自动展开（不污染页面状态）。
 */
async function testDetailsAnchorAutoOpenInPage() {
  const candidates = [...document.querySelectorAll("details")].filter(d => {
    if (d.closest("nav, header, .topnav, .topnav-dropdown")) return false;
    return !d.open;
  });

  if (candidates.length === 0) {
    return { status: "skipped_no_closed_details", ok: true, detailCount: document.querySelectorAll("details").length };
  }

  const originalUrl = location.href;
  let targetDetails = null;
  let targetId = "";
  let syntheticIdNode = null;

  // 优先找本身就带有内部 id 锚点的折叠块
  for (const d of candidates) {
    const inner = [...d.querySelectorAll("[id]")].find(el => !el.closest("summary"));
    if (inner && inner.id) {
      targetDetails = d;
      targetId = inner.id;
      break;
    }
  }

  // 若现有折叠块内部无 id，则临时给第一个折叠块内部首节点挂探针 id 测试 hash 跳转自动展开
  if (!targetDetails) {
    targetDetails = candidates[0];
    const bodyChild = [...targetDetails.children].find(c => c.tagName !== "SUMMARY");
    if (!bodyChild) {
      return { status: "skipped_empty_details", ok: true };
    }
    targetId = "__omni_cdp_details_probe__";
    bodyChild.id = targetId;
    syntheticIdNode = bodyChild;
  }

  const probeLink = document.createElement("a");
  probeLink.href = "#" + targetId;
  probeLink.style.position = "fixed";
  probeLink.style.left = "-9999px";
  document.body.appendChild(probeLink);

  let openedByAnchor = false;
  let openedBySummaryClick = false;
  try {
    probeLink.click();
    await new Promise(r => setTimeout(r, 120));
    openedByAnchor = Boolean(targetDetails.open);

    // 额外验证点击 <summary> 可切换
    targetDetails.open = false;
    const summary = targetDetails.querySelector("summary");
    if (summary) {
      summary.click();
      await new Promise(r => setTimeout(r, 50));
      openedBySummaryClick = Boolean(targetDetails.open);
    }
  } finally {
    probeLink.remove();
    if (syntheticIdNode) syntheticIdNode.removeAttribute("id");
    targetDetails.open = false;
    try {
      history.replaceState(null, "", originalUrl);
    } catch {
      // ignore
    }
  }

  return {
    status: openedByAnchor ? "passed" : "failed",
    ok: openedByAnchor,
    usedSyntheticAnchor: Boolean(syntheticIdNode),
    targetId,
    openedByAnchor,
    openedBySummaryClick,
  };
}

/**
 * 通过 CDP 真实键盘事件验证搜索弹窗（/ 或 Cmd/Ctrl+K）弹出与 Esc 关闭。
 */
async function testSearchModalViaCdp(sendPage) {
  const hasSearch = await sendPage("Runtime.evaluate", {
    expression: `Boolean(document.querySelector('[data-open-omni-search], .topnav-search-btn, #searchBtn') || document.querySelector('script[src*="site_search"]'))`,
    returnByValue: true,
  });
  if (!hasSearch.result?.value) {
    return { status: "skipped_no_search_ui", ok: true };
  }

  // 确保焦点在非输入框区域
  await sendPage("Runtime.evaluate", {
    expression: `(() => { if (document.activeElement && document.activeElement.blur) document.activeElement.blur(); document.body.focus && document.body.focus(); })()`,
  });

  const isDialogVisibleExpr = `(() => {
    const dlg = document.querySelector('.omni-search-dialog, #searchModal, .search-modal')
      || Array.from(document.querySelectorAll('[role="dialog"][aria-modal="true"]')).find((el) => {
        const st = getComputedStyle(el);
        const r = el.getBoundingClientRect();
        return !el.hidden && st.display !== 'none' && st.visibility !== 'hidden' && r.width > 0 && r.height > 0;
      });
    if (!dlg) return { visible: false, hasInput: false };
    const st = getComputedStyle(dlg);
    const r = dlg.getBoundingClientRect();
    const visible = !dlg.hidden && st.display !== 'none' && st.visibility !== 'hidden' && r.width > 0 && r.height > 0;
    const hasInput = Boolean(dlg.querySelector('input'));
    return { visible, hasInput };
  })()`;

  const tryShortcut = async (label, keyParams) => {
    await sendPage("Input.dispatchKeyEvent", { type: "keyDown", ...keyParams });
    await sendPage("Input.dispatchKeyEvent", { type: "keyUp", ...keyParams });
    for (let i = 0; i < 10; i++) {
      await delay(50);
      const state = await sendPage("Runtime.evaluate", {
        expression: isDialogVisibleExpr,
        returnByValue: true,
      });
      if (state.result?.value?.visible) {
        return { opened: true, trigger: label, ...state.result.value };
      }
    }
    return { opened: false, trigger: label };
  };

  let res = await tryShortcut("/", { key: "/", code: "Slash", text: "/", windowsVirtualKeyCode: 191, nativeVirtualKeyCode: 191 });
  if (!res.opened) {
    res = await tryShortcut("Cmd+K", { key: "k", code: "KeyK", modifiers: 4, windowsVirtualKeyCode: 75, nativeVirtualKeyCode: 75 });
  }
  if (!res.opened) {
    res = await tryShortcut("Ctrl+K", { key: "k", code: "KeyK", modifiers: 2, windowsVirtualKeyCode: 75, nativeVirtualKeyCode: 75 });
  }

  let closedByEsc = false;
  if (res.opened) {
    await sendPage("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "Escape",
      code: "Escape",
      windowsVirtualKeyCode: 27,
      nativeVirtualKeyCode: 27,
    });
    await sendPage("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Escape",
      code: "Escape",
      windowsVirtualKeyCode: 27,
      nativeVirtualKeyCode: 27,
    });
    for (let i = 0; i < 10; i++) {
      await delay(50);
      const state = await sendPage("Runtime.evaluate", {
        expression: isDialogVisibleExpr,
        returnByValue: true,
      });
      if (!state.result?.value?.visible) {
        closedByEsc = true;
        break;
      }
    }
  }

  let residualHiddenAriaModal = 0;
  if (closedByEsc) {
    const postCheck = await sendPage("Runtime.evaluate", {
      expression: `(() => {
        let count = 0;
        for (const el of document.querySelectorAll('[aria-modal="true"]')) {
          let cur = el;
          while (cur && cur.nodeType === 1) {
            const st = getComputedStyle(cur);
            if (cur.hidden || cur.hasAttribute('hidden') || st.display === 'none' || st.visibility === 'hidden' || cur.getAttribute('aria-hidden') === 'true') {
              count++;
              break;
            }
            cur = cur.parentElement;
          }
        }
        return count;
      })()`,
      returnByValue: true,
    });
    residualHiddenAriaModal = Number(postCheck.result?.value || 0);
  }

  const ok = Boolean(res.opened && res.hasInput && closedByEsc && residualHiddenAriaModal === 0);
  return {
    status: ok ? "passed" : "failed",
    ok,
    opened: Boolean(res.opened),
    trigger: res.trigger,
    hasInput: Boolean(res.hasInput),
    closedByEsc,
    residualHiddenAriaModal,
  };
}

async function waitPageSettled(sendPage, expectedUrl, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let loaded = false;
  while (Date.now() < deadline) {
    const res = await sendPage("Runtime.evaluate", {
      expression: "document.readyState",
      returnByValue: true,
    });
    if (res.result?.value === "complete") {
      loaded = true;
      break;
    }
    await delay(50);
  }
  if (!loaded) {
    throw new Error(`页面加载超时: ${expectedUrl}`);
  }

  // 等待字体与离线 MathJax 渲染完成（最多 5s，避免无 MathJax 页面阻塞）
  await sendPage("Runtime.evaluate", {
    expression: `(async () => {
      const wait = ms => new Promise(r => setTimeout(r, ms));
      try {
        if (document.fonts && document.fonts.ready) {
          await Promise.race([document.fonts.ready, wait(2000)]);
        }
      } catch {}
      try {
        if (window.MathJax && window.MathJax.startup && window.MathJax.startup.promise) {
          await Promise.race([window.MathJax.startup.promise, wait(4000)]);
        }
      } catch {}
      await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
      return true;
    })()`,
    awaitPromise: true,
    returnByValue: true,
  });
}

async function inspectSinglePage(cdp, pageUrl, pageIndex, opts, allowedOrigin) {
  const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
  const sendPage = (method, params = {}) => cdp.send(method, params, sessionId);

  const pageErrors = [];
  const consoleErrors = [];
  const failedRequests = [];
  const httpErrors = [];
  const externalRequests = [];
  const warnings = [];
  const requestUrlMap = new Map();

  const isImplicitFavicon = urlStr => {
    if (!urlStr || opts.strictFavicon) return false;
    try {
      const u = new URL(urlStr);
      return u.origin === allowedOrigin && u.pathname === "/favicon.ico";
    } catch {
      return false;
    }
  };

  const unsubscribe = cdp.onEvent(msg => {
    if (msg.sessionId !== sessionId) return;
    const { method, params } = msg;

    if (method === "Runtime.exceptionThrown") {
      const det = params.exceptionDetails || {};
      pageErrors.push({
        text: det.text || "Uncaught exception",
        description: det.exception?.description || "",
        url: det.url || "",
        lineNumber: det.lineNumber ?? null,
      });
    } else if (method === "Runtime.consoleAPICalled") {
      if (params.type === "error") {
        const text = (params.args || []).map(a => a.value ?? a.description ?? a.type).join(" ");
        consoleErrors.push({ source: "console.error", text });
      }
    } else if (method === "Log.entryAdded") {
      const entry = params.entry || {};
      if (entry.level === "error") {
        if (entry.source === "network" && isImplicitFavicon(entry.url)) {
          warnings.push({ source: "implicit-favicon", text: entry.text || "", url: entry.url || "" });
        } else {
          consoleErrors.push({
            source: entry.source || "browser-log",
            text: entry.text || "",
            url: entry.url || "",
          });
        }
      }
    } else if (method === "Network.requestWillBeSent") {
      const reqUrl = params.request?.url || "";
      requestUrlMap.set(params.requestId, reqUrl);
      if (/^https?:/i.test(reqUrl)) {
        try {
          const reqOrigin = new URL(reqUrl).origin;
          if (reqOrigin !== allowedOrigin) {
            externalRequests.push({ url: reqUrl, type: params.type || "" });
          }
        } catch {
          externalRequests.push({ url: reqUrl, type: params.type || "" });
        }
      }
    } else if (method === "Network.responseReceived") {
      const status = params.response?.status ?? 0;
      const respUrl = params.response?.url || requestUrlMap.get(params.requestId) || "";
      if (status >= 400) {
        if (status === 404 && isImplicitFavicon(respUrl)) {
          warnings.push({ source: "implicit-favicon-404", url: respUrl, status });
        } else {
          httpErrors.push({
            url: respUrl,
            status,
            statusText: params.response?.statusText || "",
            type: params.type || "",
          });
        }
      }
    } else if (method === "Network.loadingFailed") {
      if (params.canceled) return;
      failedRequests.push({
        url: requestUrlMap.get(params.requestId) || "",
        errorText: params.errorText || "loadingFailed",
        type: params.type || "",
      });
    }
  });

  try {
    await sendPage("Page.enable");
    await sendPage("Runtime.enable");
    await sendPage("Log.enable");
    await sendPage("Network.enable");

    const firstVp = opts.viewports[0];
    await sendPage("Emulation.setDeviceMetricsOverride", {
      width: firstVp.width,
      height: firstVp.height,
      deviceScaleFactor: 1,
      mobile: false,
    });

    const nav = await sendPage("Page.navigate", { url: pageUrl });
    if (nav.errorText) {
      throw new Error(`导航失败 (${pageUrl}): ${nav.errorText}`);
    }
    await waitPageSettled(sendPage, pageUrl, opts.timeoutMs);

    // 1. 多视口（含桌面与移动端 390x844）溢出检查 + 截图
    const viewportResults = [];
    const screenshots = [];
    for (const vp of opts.viewports) {
      await sendPage("Emulation.setDeviceMetricsOverride", {
        width: vp.width,
        height: vp.height,
        deviceScaleFactor: 1,
        mobile: vp.width <= 480,
      });
      await sendPage("Runtime.evaluate", {
        expression: `new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 80))))`,
        awaitPromise: true,
      });
      const ov = await sendPage("Runtime.evaluate", {
        expression: `(${inspectViewportOverflow.toString()})()`,
        returnByValue: true,
      });
      const vpRecord = {
        viewport: `${vp.width}x${vp.height}`,
        ...(ov.result?.value || { ok: false }),
      };
      viewportResults.push(vpRecord);

      if (opts.screenshotsDir) {
        mkdirSync(opts.screenshotsDir, { recursive: true });
        const filename = `${pageSlug(pageUrl, pageIndex)}_${vp.width}x${vp.height}.png`;
        const fullPath = resolve(opts.screenshotsDir, filename);
        const shot = await sendPage("Page.captureScreenshot", { format: "png" });
        writeFileSync(fullPath, Buffer.from(shot.data, "base64"));
        screenshots.push(fullPath);
      }
    }

    // 切回首个桌面视口进行 DOM / 交互检查
    await sendPage("Emulation.setDeviceMetricsOverride", {
      width: firstVp.width,
      height: firstVp.height,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await delay(50);

    // 2. DOM 质量检查（SVG、裸露 Markdown、吞尖括号、button type）
    const domEval = await sendPage("Runtime.evaluate", {
      expression: `(${inspectDomInPage.toString()})()`,
      returnByValue: true,
    });
    if (domEval.exceptionDetails) {
      throw new Error(`DOM 检查脚本异常: ${domEval.exceptionDetails.exception?.description || domEval.exceptionDetails.text}`);
    }
    const dom = domEval.result.value;

    // 3. <details> 锚点自动展开测试
    const detailsEval = await sendPage("Runtime.evaluate", {
      expression: `(${testDetailsAnchorAutoOpenInPage.toString()})()`,
      awaitPromise: true,
      returnByValue: true,
    });
    const detailsAnchor = detailsEval.exceptionDetails
      ? { ok: false, status: "error", error: detailsEval.exceptionDetails.exception?.description || "" }
      : detailsEval.result.value;

    // 4. 搜索弹窗快捷键测试
    const searchModal = await testSearchModalViaCdp(sendPage);

    // 汇总硬断言失败项
    const failures = [];
    if (pageErrors.length > 0) failures.push(`pageerror=${pageErrors.length}`);
    if (consoleErrors.length > 0) failures.push(`console.error=${consoleErrors.length}`);
    if (failedRequests.length > 0) failures.push(`network.loadingFailed=${failedRequests.length}`);
    if (httpErrors.length > 0) failures.push(`http>=400=${httpErrors.length}`);
    if (externalRequests.length > 0) failures.push(`externalCDN=${externalRequests.length}`);
    for (const vr of viewportResults) {
      if (!vr.ok) {
        const parts = [];
        if (vr.overflowPx > 2) parts.push(`根页面横向溢出 ${vr.overflowPx}px`);
        if (vr.tableOverflowOffenders && vr.tableOverflowOffenders.length > 0) {
          parts.push(`宽表溢出=${vr.tableOverflowOffenders.length}`);
        }
        failures.push(`视口 ${vr.viewport} ${parts.join(" + ") || "横向溢出"}`);
      }
    }
    if (dom.svgReport.outOfBounds.length > 0) {
      failures.push(`内联 SVG 文本越界=${dom.svgReport.outOfBounds.length}`);
    }
    if (dom.svgReport.textOverlaps.length > 0) {
      failures.push(`内联 SVG 文本重叠=${dom.svgReport.textOverlaps.length}`);
    }
    if (dom.svgReport.brokenExternalSvgs.length > 0) {
      failures.push(`外链 SVG 破损=${dom.svgReport.brokenExternalSvgs.length}`);
    }
    if (dom.textQuality.rawMarkdownFindings.length > 0) {
      failures.push(`可见正文裸露 Markdown=${dom.textQuality.rawMarkdownFindings.length}`);
    }
    if (dom.textQuality.swallowedAngleBrackets.length > 0) {
      failures.push(`尖括号吞字异常=${dom.textQuality.swallowedAngleBrackets.length}`);
    }
    if (dom.buttonAudit.missingOrInvalidType.length > 0) {
      failures.push(`非表单 button 缺少 type="button"=${dom.buttonAudit.missingOrInvalidType.length}`);
    }
    if (dom.ariaModalAudit && dom.ariaModalAudit.hiddenAriaModalViolations.length > 0) {
      failures.push(`隐藏元素残留 aria-modal="true"=${dom.ariaModalAudit.hiddenAriaModalViolations.length}`);
    }
    if (!detailsAnchor.ok) {
      failures.push(`<details> 锚点自动展开失败 (${detailsAnchor.status})`);
    }
    if (!searchModal.ok) {
      failures.push(`搜索弹窗快捷键交互失败 (${searchModal.status})`);
    }

    return {
      url: pageUrl,
      title: dom.title,
      passed: failures.length === 0,
      failures,
      runtime: {
        pageErrors,
        consoleErrors,
        failedRequests,
        httpErrors,
        externalRequests,
        warnings,
      },
      viewports: viewportResults,
      screenshots,
      svg: dom.svgReport,
      textQuality: dom.textQuality,
      buttons: dom.buttonAudit,
      ariaModal: dom.ariaModalAudit,
      detailsAnchor,
      searchModal,
      discoveredWavUrls: dom.audioSrcs,
      discoveredOggUrls: dom.oggSrcs || [],
    };
  } finally {
    unsubscribe();
    try {
      await cdp.send("Target.closeTarget", { targetId });
    } catch {
      // ignore
    }
  }
}

function printHumanSummary(report) {
  console.log("\n================ 真实浏览器 CDP 自动化验收汇总 ================");
  console.log(`入口 URL    : ${report.entryUrl}`);
  console.log(`浏览器版本  : ${report.browser}`);
  console.log(`验收页面数  : ${report.pages.length}`);

  if (report.http206) {
    const tag = report.http206.passed ? "PASS" : "FAIL";
    const oggInfo = report.http206.ogg206
      ? (report.http206.ogg206.status === "skipped_empty_manifest"
          ? "ogg=SKIPPED(empty)"
          : `ogg=${report.http206.ogg206.passed ? "PASS" : "FAIL"}(${report.http206.ogg206.totalBytes} B)`)
      : "";
    console.log(`HTTP 206/安全: [${tag}] wav=${report.http206.wavUrl || "(未找到)"} (${report.http206.totalBytes} B)${oggInfo ? " | " + oggInfo : ""}`);
    if (!report.http206.passed) {
      for (const f of report.http206.failures) console.log(`  - ${f}`);
    }
  } else {
    console.log("HTTP 206/安全: [SKIPPED]");
  }

  for (const p of report.pages) {
    const tag = p.passed ? "PASS" : "FAIL";
    const vpSummary = p.viewports
      .map(v => `${v.viewport}:${v.ok ? "OK" : `OVERFLOW(${v.overflowPx}px)`}`)
      .join(", ");
    const hiddenModalViolations = p.ariaModal?.hiddenAriaModalViolations?.length ?? 0;
    console.log(
      `页面 [${tag}] ${p.url}\n` +
      `  视口: ${vpSummary} | inlineSVG=${p.svg.inlineChecked} imgSVG=${p.svg.externalImgChecked} | ` +
      `buttons=${p.buttons.totalChecked} | hiddenAriaModal=${hiddenModalViolations} | details=${p.detailsAnchor.status} | search=${p.searchModal.status}`,
    );
    if (p.screenshots.length > 0) {
      console.log(`  截图: ${p.screenshots.join(", ")}`);
    }
    if (!p.passed) {
      for (const f of p.failures) console.log(`  - 失败项: ${f}`);
    }
  }

  console.log("---------------------------------------------------------------");
  console.log(`最终结论: ${report.passed ? "ALL PASS (exit 0)" : "FAILED (exit 1)"}`);
  console.log("===============================================================\n");
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return 0;
  }

  const pageUrls = resolvePageUrls(opts.url, opts.pages);
  const allowedOrigin = new URL(opts.url).origin;
  const chromeBin = findChromeBinary(opts.chromeBin);
  const cdpPort = opts.cdpPort || (await getFreePort());
  const profileDir = mkdtempSync(join(tmpdir(), "omni-site-cdp-"));

  let chromeHandle = null;
  let cdp = null;

  try {
    chromeHandle = await launchChrome(chromeBin, cdpPort, profileDir, opts.timeoutMs);
    cdp = new CdpClient(chromeHandle.versionInfo.webSocketDebuggerUrl, opts.timeoutMs);
    await cdp.connect();

    const pageReports = [];
    const discoveredWavUrls = [];
    const discoveredOggUrls = [];
    for (let i = 0; i < pageUrls.length; i++) {
      const rep = await inspectSinglePage(cdp, pageUrls[i], i, opts, allowedOrigin);
      pageReports.push(rep);
      for (const wav of rep.discoveredWavUrls) {
        if (!discoveredWavUrls.includes(wav)) discoveredWavUrls.push(wav);
      }
      for (const ogg of rep.discoveredOggUrls || []) {
        if (!discoveredOggUrls.includes(ogg)) discoveredOggUrls.push(ogg);
      }
    }

    let http206Report = null;
    if (!opts.skipHttp206) {
      http206Report = await verifyHttp206AndSecurity(
        opts.url,
        opts.wav,
        discoveredWavUrls,
        discoveredOggUrls,
        opts.timeoutMs,
      );
    }

    const allPagesPassed = pageReports.every(p => p.passed);
    const http206Passed = opts.skipHttp206 ? true : Boolean(http206Report?.passed);
    const report = {
      timestamp: new Date().toISOString(),
      entryUrl: opts.url,
      browser: chromeHandle.versionInfo.Browser || "Chrome",
      viewports: opts.viewports.map(v => `${v.width}x${v.height}`),
      passed: allPagesPassed && http206Passed,
      http206: http206Report,
      pages: pageReports.map(({ discoveredWavUrls: _dropW, discoveredOggUrls: _dropO, ...rest }) => rest),
    };

    if (opts.jsonOut) {
      const outPath = resolve(opts.jsonOut);
      mkdirSync(dirname(outPath), { recursive: true });
      writeFileSync(outPath, JSON.stringify(report, null, 2) + "\n", "utf8");
    }

    if (opts.jsonOnly) {
      console.log(JSON.stringify(report, null, 2));
    } else {
      printHumanSummary(report);
      console.log(JSON.stringify(report, null, 2));
    }

    return report.passed ? 0 : 1;
  } finally {
    await shutdownChrome(cdp, chromeHandle, profileDir);
  }
}

main()
  .then(code => process.exit(code))
  .catch(err => {
    console.error(`[verify_site_browser] 运行失败: ${err?.stack || err}`);
    process.exit(1);
  });
