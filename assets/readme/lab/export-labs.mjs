#!/usr/bin/env node
/**
 * Zero-dependency Node (v20/v22+) verification contract for all 17 interactive
 * browser tools in assets/readme/lab/ (6 core labs lab01..lab06 + 11 topic
 * micro-simulators sim01..sim19).
 *
 * Usage:
 *   node assets/readme/lab/export-labs.mjs --check [--verbose]
 *
 * Checks:
 *   1. Offline / safety policy across all 17 tools: zero external CDN
 *      <script>/<link>/@import URLs, zero autoplay attributes or init-time
 *      audio playback, local lab_core.{css,js} presence & references, visible
 *      volume-safety notice on audio labs, and consistent back-link pill
 *      navigation (site/ <-> site_en/).
 *   2. Deterministic model execution inside Node vm.Context: verifies syntax
 *      of all inline scripts and concrete textbook numerical & audio invariants
 *      across lab01..lab06 (including fixed shared export gain & WAV encoding).
 *   3. Full ?lang=en bilingual UI + Canvas verification inside a lightweight
 *      HTML/DOM/Canvas/AudioContext VM harness across all 17 tools: asserts
 *      ZERO stray CJK characters across document.title, aria-labels, 17-tool
 *      switcher, DOM text/HTML, and Canvas fillText/strokeText calls!
 */

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { basename } from "node:path";
import { types } from "node:util";
import vm from "node:vm";

const VERBOSE = process.argv.includes("--verbose");
const CHECK_MODE = process.argv.includes("--check") || !process.argv.includes("--help");

if (process.argv.includes("--help")) {
  console.log("Usage: node assets/readme/lab/export-labs.mjs --check [--verbose]");
  process.exit(0);
}

const fileUrl = name => new URL(name, import.meta.url);
const MANIFEST_URL = new URL("../../../scripts/book_manifest.json", import.meta.url);
const BOOK_MANIFEST = JSON.parse(readFileSync(MANIFEST_URL, "utf8"));
const IS_V3_ACTIVE = BOOK_MANIFEST?.v3_architecture?.active === true;
const RETIRED_LAB_REDIRECTS_MAP =
  BOOK_MANIFEST?.v3_architecture?.retired_lab_redirects && typeof BOOK_MANIFEST.v3_architecture.retired_lab_redirects === "object"
    ? BOOK_MANIFEST.v3_architecture.retired_lab_redirects
    : {};

// Matches CJK Unified Ideographs, Extension A, Compatibility Ideographs, CJK punctuation, fullwidth punctuation
const CJK_RE = /[\u3000-\u303F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]/;

const LABS = [
  { id: "lab01", file: "lab01_mel_rvq_codec.html", modelVar: "Lab1", hasAudio: true, hasV2Audio: true, sitePages: ["index.html", "00a_quickstart.html"] },
  { id: "lab02", file: "lab02_delay_pattern_tmrope.html", modelVar: "Lab2", hasAudio: false, sitePages: ["index.html", "06_multistream-omni-architectures.html"] },
  { id: "lab03", file: "lab03_flow_matching_ode.html", modelVar: "Lab3", hasAudio: true, hasV2Audio: true, focusTabCheck: { query: "mdlm", tabId: "tab-mdlm", panelId: "panel-mdlm" }, sitePages: ["index.html", "05_tts-speech-generation.html"] },
  { id: "lab04", file: "lab04_duplex_latency_bargein.html", modelVar: "Lab4", hasAudio: true, hasV2Audio: true, focusTabCheck: { query: "microscope", tabId: "tab-microscope", panelId: "panel-microscope" }, sitePages: ["index.html", "00a_quickstart.html", "09_full-duplex-dialogue.html"] },
  { id: "lab05", file: "lab05_grpo_diffro_alignment.html", modelVar: "Lab5", hasAudio: true, hasV2Audio: true, focusTabCheck: { query: "gspo", tabId: "tab-gspo", panelId: "panel-gspo" }, sitePages: ["index.html", "13_audio-reinforcement-learning.html"] },
  { id: "lab06", file: "lab06_quantization_vram_spatial.html", modelVar: "Lab6", hasAudio: true, focusTabCheck: { query: "spatial", tabId: "tab-6b", panelId: "panel-6b" }, sitePages: ["index.html", "14_streaming-serving-edge.html", "18_spatial-array-enhancement-bridge.html"] },
];

const SIMS = [
  { id: "sim01", file: "sim01_math_sampling_stft_rope.html", hasAudio: true, hasV2Audio: true, focusTabCheck: { query: "mel_rf", tabId: "tabBtnMelRf", panelId: "modMelRf" }, sitePages: ["index.html", "00_math-foundations.html"] },
  { id: "sim02", file: "sim02_frontend_mel_rf.html", hasAudio: true, hasV2Audio: true, focusTabCheck: { query: "rf", tabId: "tab-rf", panelId: "panel-rf" }, sitePages: ["index.html", "02_acoustic-frontends-ssl.html"] },
  { id: "sim04", file: "sim04_ctc_rnnt_lattice.html", focusTabCheck: { query: "rnnt", tabId: "tab-rnnt", panelId: "panel-rnnt" }, sitePages: ["index.html", "04_asr-translation-speaker.html"] },
  { id: "sim09", file: "sim09_data_mix_replay.html", focusTabCheck: { query: "replay", tabId: "tab-replay", panelId: "panel-replay" }, sitePages: ["index.html", "11_data-engineering-and-multimodal-pretraining.html", "12_multimodal-sft-and-preference.html"] },
  { id: "sim12", file: "sim12_wer_cer_mer_diff.html", sitePages: ["index.html", "15_evaluation-benchmarks-selection.html"], allowCodeSwitchSample: true },
  { id: "sim13", file: "sim13_watermark_privacy.html", hasAudio: true, hasV2Audio: true, focusTabCheck: { query: "mc", tabId: "tab-mc", panelId: "panel-mc" }, sitePages: ["index.html", "16_safety-watermarking-privacy.html"] },
  { id: "sim14", file: "sim14_masked_diffusion_lm.html", focusTabCheck: { query: "sigma", tabId: "tab-sigma", panelId: "panel-sigma" }, sitePages: ["index.html", "17_continuous-and-diffusion-audio-lm.html"] },
  { id: "sim16", file: "sim16_av_lipsync_estop.html", hasAudio: true, hasV2Audio: true, focusTabCheck: { query: "estop", tabId: "tab-estop", panelId: "panel-estop" }, sitePages: ["index.html", "19_embodied-av-avatars-gui-agents.html"] },
  { id: "sim17", file: "sim17_audio_reasoning_sarcasm.html", hasAudio: true, hasV2Audio: true, sitePages: ["index.html", "07_audio-understanding-reasoning.html"] },
  { id: "sim18", file: "sim18_duplex_timeline_microscope.html", sitePages: ["index.html", "09_full-duplex-dialogue.html"] },
  { id: "sim19", file: "sim19_serving_rl_step_sandbox.html", sitePages: ["index.html", "13_audio-reinforcement-learning.html", "14_streaming-serving-edge.html"] },
];

const EXTRA_SIM_METADATA = {
  sim21: { id: "sim21", file: "sim21_token_packing_mask_formats.html", focusTabCheck: { query: "labels", tabId: "tab-labels", panelId: "panel-labels" }, sitePages: ["index.html"] },
};

function isRedirectShellOnDisk(file) {
  const url = fileUrl(file);
  if (!existsSync(url)) return false;
  const html = readFileSync(url, "utf8");
  return Buffer.byteLength(html, "utf8") < 1500 && /http-equiv\s*=\s*["']?refresh["']?/i.test(html);
}

function resolveManifestTools() {
  const labMetaById = new Map(LABS.map(item => [item.id, item]));
  const simMetaById = new Map(SIMS.map(item => [item.id, item]));
  const retiredFiles = new Set();
  for (const file of Object.keys(RETIRED_LAB_REDIRECTS_MAP)) {
    if (IS_V3_ACTIVE || isRedirectShellOnDisk(file)) {
      retiredFiles.add(file);
    }
  }

  const manifestLabs = Array.isArray(BOOK_MANIFEST.browser_labs)
    ? BOOK_MANIFEST.browser_labs.filter(item => item && item.authored !== false)
    : [];
  const manifestSims = Array.isArray(BOOK_MANIFEST.micro_simulators)
    ? BOOK_MANIFEST.micro_simulators.filter(item => item && item.authored !== false)
    : [];

  const activeLabs = [];
  for (const entry of manifestLabs) {
    const file = basename(String(entry.file || ""));
    if (!file || retiredFiles.has(file)) continue;
    const meta = labMetaById.get(entry.id) || { id: entry.id, file, sitePages: ["index.html"] };
    activeLabs.push({ ...meta, id: entry.id, file });
  }

  const activeSims = [];
  const seenSimFiles = new Set();
  for (const entry of manifestSims) {
    const file = basename(String(entry.file || ""));
    if (!file || retiredFiles.has(file)) continue;
    const meta = simMetaById.get(entry.id) || EXTRA_SIM_METADATA[entry.id] || { id: entry.id, file, sitePages: ["index.html"] };
    activeSims.push({ ...meta, id: entry.id, file });
    seenSimFiles.add(file);
  }
  for (const extra of Object.values(EXTRA_SIM_METADATA)) {
    if (extra.file && !seenSimFiles.has(extra.file) && !retiredFiles.has(extra.file) && existsSync(fileUrl(extra.file))) {
      activeSims.push({ ...extra });
      seenSimFiles.add(extra.file);
    }
  }

  const retiredRedirects = Object.entries(RETIRED_LAB_REDIRECTS_MAP)
    .filter(([file]) => retiredFiles.has(file))
    .map(([file, spec]) => ({
      file,
      id: String(spec.id || file.slice(0, 5)),
      defaultTarget: String(spec.default_target || ""),
      defaultTargetPath: String(spec.default_target_path || ""),
      defaultTab: String(spec.default_tab || ""),
      tabRoutes: spec.tab_routes && typeof spec.tab_routes === "object" ? spec.tab_routes : {},
      preserveParams: Array.isArray(spec.preserve_params) ? spec.preserve_params : ["lang", "embed", "theme"],
    }));

  return { activeLabs, activeSims, retiredRedirects };
}

const {
  activeLabs: ACTIVE_LABS,
  activeSims: ACTIVE_SIMS,
  retiredRedirects: RETIRED_REDIRECTS,
} = resolveManifestTools();

const EXPECTED_TOOL_COUNT = ACTIVE_LABS.length + ACTIVE_SIMS.length;

const LAB_CORE_JS = readFileSync(fileUrl("lab_core.js"), "utf8");

function stripTags(html) {
  return String(html)
    .replace(/<[^>]+>/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, " ")
    .trim();
}

function decodeEntities(str) {
  return String(str)
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'");
}

function parseAttributes(attrStr) {
  const attrs = Object.create(null);
  const re = /([a-zA-Z_:][-a-zA-Z0-9_:.]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(attrStr)) !== null) {
    const key = m[1].toLowerCase();
    const val = m[2] ?? m[3] ?? m[4] ?? "";
    attrs[key] = decodeEntities(val);
  }
  return attrs;
}

/**
 * Lightweight zero-dependency HTML DOM parser tailored to self-contained lab
 * documents. Builds a tree of MockElement nodes supporting getElementById,
 * querySelectorAll, dataset, className, attributes, textContent, innerHTML,
 * Canvas 2D text logging, and event dispatch.
 */
function buildMockDom(html, { lang = "en", fileName = "lab.html", extraQuery = "" } = {}) {
  const canvasLogs = [];
  const audioPlayCalls = [];
  const webAudioStartCalls = [];
  const createdBlobs = [];
  const scheduledTimers = [];
  const storageMap = new Map();
  let timerIdSeq = 1;

  class MockCanvasContext2D {
    constructor(canvasId) {
      this.canvasId = canvasId;
      this.fillStyle = "";
      this.strokeStyle = "";
      this.lineWidth = 1;
      this.font = "";
      this.textAlign = "left";
      this.textBaseline = "alphabetic";
      this.globalAlpha = 1;
      this.lineCap = "butt";
      this.lineJoin = "miter";
    }
    clearRect() {}
    fillRect() {}
    strokeRect() {}
    rect() {}
    roundRect() {}
    clip() {}
    beginPath() {}
    closePath() {}
    moveTo() {}
    lineTo() {}
    quadraticCurveTo() {}
    bezierCurveTo() {}
    arc() {}
    ellipse() {}
    stroke() {}
    fill() {}
    setLineDash() {}
    setTransform() {}
    resetTransform() {}
    save() {}
    restore() {}
    translate() {}
    rotate() {}
    scale() {}
    createLinearGradient() { return { addColorStop() {} }; }
    createRadialGradient() { return { addColorStop() {} }; }
    createImageData(w, h) { return { width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w * h * 4)) }; }
    putImageData() {}
    getImageData(_x, _y, w, h) { return { width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w * h * 4)) }; }
    fillText(text) {
      canvasLogs.push({ canvasId: this.canvasId, op: "fillText", text: String(text) });
    }
    strokeText(text) {
      canvasLogs.push({ canvasId: this.canvasId, op: "strokeText", text: String(text) });
    }
    measureText(text) {
      return { width: String(text).length * 7 };
    }
  }

  class MockElement {
    constructor(tag, attrs = {}) {
      this.tagName = tag.toUpperCase();
      this.tag = tag.toLowerCase();
      this.attributes = Object.create(null);
      this.children = [];
      this.parent = null;
      this._textParts = [];
      this._innerHTML = null;
      this._listeners = Object.create(null);
      this.style = Object.create(null);
      this.dataset = Object.create(null);
      this.checked = false;
      this.selected = false;
      this.disabled = false;
      this.hidden = false;
      this.value = "";
      this.src = "";
      this.width = 0;
      this.height = 0;
      this.scrollHeight = 640;
      this.offsetWidth = 800;
      this._ctx2d = null;
      this.classList = {
        add: (...names) => {
          const set = new Set((this.className || "").split(/\s+/).filter(Boolean));
          for (const n of names) if (n) set.add(n);
          this.className = [...set].join(" ");
        },
        remove: (...names) => {
          const set = new Set((this.className || "").split(/\s+/).filter(Boolean));
          for (const n of names) set.delete(n);
          this.className = [...set].join(" ");
        },
        contains: name => (this.className || "").split(/\s+/).includes(name),
        toggle: (name, force) => {
          const has = this.classList.contains(name);
          const next = force !== undefined ? Boolean(force) : !has;
          if (next) this.classList.add(name);
          else this.classList.remove(name);
          return next;
        },
      };

      for (const [k, v] of Object.entries(attrs)) {
        this.setAttribute(k, v);
      }
      if ("checked" in attrs) this.checked = true;
      if ("selected" in attrs) this.selected = true;
      if ("disabled" in attrs) this.disabled = true;
      if ("hidden" in attrs) this.hidden = true;
      if ("value" in attrs) this.value = attrs.value;
      if ("width" in attrs) this.width = Number(attrs.width) || 0;
      if ("height" in attrs) this.height = Number(attrs.height) || 0;
    }

    get id() { return this.attributes.id || ""; }
    set id(v) {
      this.setAttribute("id", String(v));
      if (v) byId.set(String(v), this);
    }

    get parentNode() { return this.parent; }
    get parentElement() { return this.parent; }
    get childNodes() { return this.children; }
    get firstChild() { return this.children[0] || null; }
    get lastChild() { return this.children[this.children.length - 1] || null; }
    get options() { return this.querySelectorAll("option"); }

    replaceChildren(...nodes) {
      for (const c of this.children) c.parent = null;
      this._innerHTML = null;
      this._textParts = [];
      this.children = [];
      for (const n of nodes) {
        if (typeof n === "string") {
          const tn = new MockElement("#text", {});
          tn._textParts = [n];
          this.appendChild(tn);
        } else if (n) {
          this.appendChild(n);
        }
      }
    }

    appendChild(child) {
      if (!child) return child;
      this._innerHTML = null;
      child.parent = this;
      this.children.push(child);
      if (!allElements.includes(child)) allElements.push(child);
      if (child.id) byId.set(child.id, child);
      return child;
    }

    insertBefore(child, ref) {
      if (!child) return child;
      child.parent = this;
      const idx = ref ? this.children.indexOf(ref) : -1;
      if (idx === -1) this.children.push(child);
      else this.children.splice(idx, 0, child);
      if (!allElements.includes(child)) allElements.push(child);
      if (child.id) byId.set(child.id, child);
      return child;
    }

    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx !== -1) this.children.splice(idx, 1);
      if (child) child.parent = null;
      return child;
    }

    querySelectorAll(sel) {
      const matched = [];
      const walk = node => {
        for (const c of node.children) {
          if (c.tag === "script" || c.tag === "style") continue;
          if (matchesSelector(c, sel)) matched.push(c);
          walk(c);
        }
      };
      walk(this);
      return matched;
    }

    querySelector(sel) {
      return this.querySelectorAll(sel)[0] || null;
    }

    closest(sel) {
      let cur = this;
      while (cur && cur.tag !== "document") {
        if (matchesSelector(cur, sel)) return cur;
        cur = cur.parent;
      }
      return null;
    }

    get className() { return this.attributes.class || ""; }
    set className(v) { this.setAttribute("class", String(v)); }

    get lang() { return this.attributes.lang || ""; }
    set lang(v) { this.setAttribute("lang", String(v)); }

    get href() { return this.attributes.href || ""; }
    set href(v) { this.setAttribute("href", String(v)); }

    setAttribute(name, value) {
      const k = name.toLowerCase();
      const v = String(value);
      this.attributes[k] = v;
      if (k === "id" && v) byId.set(v, this);
      if (k.startsWith("data-")) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        this.dataset[camel] = v;
      }
    }

    getAttribute(name) {
      const k = name.toLowerCase();
      return k in this.attributes ? this.attributes[k] : null;
    }

    hasAttribute(name) {
      return name.toLowerCase() in this.attributes;
    }

    removeAttribute(name) {
      const k = name.toLowerCase();
      delete this.attributes[k];
      if (k === "hidden") this.hidden = false;
    }

    focus() {}

    get textContent() {
      if (this._innerHTML !== null) return stripTags(this._innerHTML);
      let out = this._textParts.join("");
      for (const c of this.children) {
        if (c.tag === "script" || c.tag === "style" || c.tag === "noscript") continue;
        out += c.textContent;
      }
      return out;
    }

    set textContent(val) {
      for (const c of this.children) c.parent = null;
      this._innerHTML = null;
      this.children = [];
      this._textParts = [String(val)];
    }

    get innerHTML() {
      if (this._innerHTML !== null) return this._innerHTML;
      return this.textContent;
    }

    set innerHTML(val) {
      for (const c of this.children) c.parent = null;
      this._innerHTML = String(val);
      this.children = [];
      this._textParts = [];
    }

    addEventListener(type, fn) {
      if (!this._listeners[type]) this._listeners[type] = [];
      this._listeners[type].push(fn);
    }

    dispatchEvent(type, extra = {}) {
      const ev = { type, target: this, currentTarget: this, ...extra };
      for (const fn of this._listeners[type] || []) {
        fn.call(this, ev);
      }
    }

    click() {
      this.dispatchEvent("click");
    }

    getContext(kind) {
      if (kind === "2d") {
        if (!this._ctx2d) this._ctx2d = new MockCanvasContext2D(this.id || this.tag);
        return this._ctx2d;
      }
      return null;
    }

    getBoundingClientRect() {
      return { left: 0, top: 0, width: this.width || 520, height: this.height || 252 };
    }

    setPointerCapture() {}

    pause() {}
    play() {
      audioPlayCalls.push(this.id || this.tag);
      return Promise.resolve();
    }
  }

  const voidTags = new Set(["meta", "link", "input", "br", "hr", "img", "source", "area", "base", "col", "embed", "param", "track", "wbr"]);
  const root = new MockElement("document", {});
  const allElements = [];
  const byId = new Map();

  // Strip comments, then tokenize tags & text while skipping script/style inner content
  const cleaned = html.replace(/<!--[\s\S]*?-->/g, "");
  const stack = [root];
  let pos = 0;
  let docTitle = "";

  function appendTextTo(parent, text) {
    if (!text) return;
    if (parent.tag === "script" || parent.tag === "style" || parent.tag === "title" || parent.tag === "document") {
      parent._textParts.push(text);
    } else {
      const tn = new MockElement("#text", {});
      tn._textParts = [text];
      tn.parent = parent;
      parent.children.push(tn);
    }
  }

  while (pos < cleaned.length) {
    const lt = cleaned.indexOf("<", pos);
    if (lt === -1) {
      const txt = cleaned.slice(pos);
      if (txt) appendTextTo(stack[stack.length - 1], decodeEntities(txt));
      break;
    }
    if (lt > pos) {
      const txt = cleaned.slice(pos, lt);
      appendTextTo(stack[stack.length - 1], decodeEntities(txt));
    }
    if (cleaned.startsWith("<!", lt)) {
      const gt = cleaned.indexOf(">", lt + 2);
      pos = gt === -1 ? cleaned.length : gt + 1;
      continue;
    }
    const gt = cleaned.indexOf(">", lt + 1);
    if (gt === -1) break;
    const rawTag = cleaned.slice(lt + 1, gt).trim();
    pos = gt + 1;

    if (rawTag.startsWith("/")) {
      const closeName = rawTag.slice(1).trim().toLowerCase();
      while (stack.length > 1) {
        const popped = stack.pop();
        if (popped.tag === closeName) break;
      }
      continue;
    }

    const selfClose = rawTag.endsWith("/");
    const tagBody = selfClose ? rawTag.slice(0, -1).trim() : rawTag;
    const spaceIdx = tagBody.search(/\s/);
    const tagName = (spaceIdx === -1 ? tagBody : tagBody.slice(0, spaceIdx)).toLowerCase();
    const attrStr = spaceIdx === -1 ? "" : tagBody.slice(spaceIdx + 1);
    const attrs = parseAttributes(attrStr);

    if (tagName === "script" || tagName === "style") {
      const closeRe = new RegExp(`</${tagName}\\s*>`, "i");
      const rest = cleaned.slice(pos);
      const m = closeRe.exec(rest);
      const inner = m ? rest.slice(0, m.index) : rest;
      pos = m ? pos + m.index + m[0].length : cleaned.length;
      const el = new MockElement(tagName, attrs);
      el._textParts.push(inner);
      const parent = stack[stack.length - 1];
      el.parent = parent;
      parent.children.push(el);
      allElements.push(el);
      if (el.id) byId.set(el.id, el);
      continue;
    }

    const el = new MockElement(tagName, attrs);
    const parent = stack[stack.length - 1];
    el.parent = parent;
    parent.children.push(el);
    allElements.push(el);
    if (el.id) byId.set(el.id, el);

    if (!selfClose && !voidTags.has(tagName)) {
      stack.push(el);
    }
  }

  const htmlEl = allElements.find(e => e.tag === "html") || new MockElement("html", { lang: "zh-CN" });
  const titleEl = allElements.find(e => e.tag === "title");
  docTitle = titleEl ? titleEl.textContent : "";

  function matchesSimpleSelector(el, sel) {
    sel = sel.trim();
    if (!sel) return false;
    // Parse optional tag, optional #id, optional .class, optional [attr] or [attr=val]
    const m = sel.match(/^([a-zA-Z0-9_-]+)?(?:#([a-zA-Z0-9_-]+))?((?:\.[a-zA-Z0-9_-]+)*)((?:\[[^\]]+\])*)$/);
    if (!m) return false;
    const [, tag, idPart, classes, attrPart] = m;
    if (tag && el.tag !== tag.toLowerCase()) return false;
    if (idPart && el.id !== idPart) return false;
    if (classes) {
      const elClasses = new Set((el.className || "").split(/\s+/).filter(Boolean));
      for (const cls of classes.split(".").filter(Boolean)) {
        if (!elClasses.has(cls)) return false;
      }
    }
    if (attrPart) {
      const attrRe = /\[([a-zA-Z0-9_-]+)(?:=(?:"([^"]*)"|'([^']*)'|([^\]]*)))?\]/g;
      let am;
      while ((am = attrRe.exec(attrPart)) !== null) {
        const [, attrName, v1, v2, v3] = am;
        if (!el.hasAttribute(attrName)) return false;
        const expected = v1 ?? v2 ?? v3;
        if (expected !== undefined && el.getAttribute(attrName) !== expected) return false;
      }
    }
    return true;
  }

  function matchesSelector(el, selector) {
    const groups = selector.split(",").map(s => s.trim()).filter(Boolean);
    for (const grp of groups) {
      const chain = grp.split(/\s+/).filter(Boolean);
      if (chain.length === 0) continue;
      if (!matchesSimpleSelector(el, chain[chain.length - 1])) continue;
      let cur = el.parent;
      let idx = chain.length - 2;
      while (idx >= 0 && cur && cur.tag !== "document") {
        if (matchesSimpleSelector(cur, chain[idx])) idx--;
        cur = cur.parent;
      }
      if (idx < 0) return true;
    }
    return false;
  }

  function getLiveElements() {
    const out = [];
    const walk = node => {
      for (const c of node.children) {
        out.push(c);
        walk(c);
      }
    };
    walk(root);
    return out;
  }

  function querySelectorAll(selector) {
    const matched = [];
    for (const el of getLiveElements()) {
      if (el.tag === "script" || el.tag === "style" || el.tag === "#text") continue;
      if (matchesSelector(el, selector)) matched.push(el);
    }
    return matched;
  }

  const queryStr = `?lang=${lang}${extraQuery ? "&" + extraQuery : ""}`;
  const locationObj = {
    href: `https://example.local/assets/readme/lab/${fileName}${queryStr}`,
    search: queryStr,
    pathname: `/assets/readme/lab/${fileName}`,
  };

  const historyObj = {
    state: null,
    replaceState(_state, _title, url) {
      const u = new URL(String(url), locationObj.href);
      locationObj.href = u.href;
      locationObj.search = u.search;
      locationObj.pathname = u.pathname;
    },
  };

  class MockBlob {
    constructor(parts, opts = {}) {
      this.parts = parts;
      this.type = opts.type || "";
      this.size = parts.reduce((acc, p) => acc + (p?.byteLength ?? p?.length ?? 0), 0);
    }
  }

  class MockAudioParam {
    constructor(val = 0) { this.value = val; }
    setValueAtTime(v) { this.value = v; }
    linearRampToValueAtTime(v) { this.value = v; }
    setTargetAtTime(v) { this.value = v; }
  }

  class MockAudioContext {
    constructor() { this.currentTime = 0; }
    resume() { return Promise.resolve(); }
    createOscillator() {
      return {
        type: "sine",
        frequency: new MockAudioParam(440),
        connect() {},
        disconnect() {},
        start() { webAudioStartCalls.push(this.frequency.value); },
        stop() {},
      };
    }
    createGain() {
      return { gain: new MockAudioParam(1), connect() {}, disconnect() {} };
    }
    createDelay() {
      return { delayTime: new MockAudioParam(0), connect() {}, disconnect() {} };
    }
    createStereoPanner() {
      return { pan: new MockAudioParam(0), connect() {}, disconnect() {} };
    }
    createChannelMerger() {
      return { connect() {}, disconnect() {} };
    }
    close() {}
    get destination() { return {}; }
  }

  const URLWrapper = class extends URL {};
  let blobSeq = 1;
  URLWrapper.createObjectURL = blob => {
    const id = `blob:mock/${blobSeq++}`;
    createdBlobs.push({ id, type: blob.type, size: blob.size, parts: blob.parts });
    return id;
  };
  URLWrapper.revokeObjectURL = () => {};

  const bodyEl = allElements.find(e => e.tag === "body") || new MockElement("body", {});
  const docListeners = Object.create(null);
  const documentObj = {
    documentElement: htmlEl,
    body: bodyEl,
    readyState: "complete",
    get title() { return docTitle; },
    set title(v) { docTitle = String(v); },
    getElementById: id => byId.get(id) || null,
    querySelectorAll,
    querySelector: sel => querySelectorAll(sel)[0] || null,
    createElement: tag => {
      const el = new MockElement(tag, {});
      allElements.push(el);
      return el;
    },
    createElementNS: (_ns, tag) => {
      const el = new MockElement(tag, {});
      allElements.push(el);
      return el;
    },
    createTextNode: text => {
      const node = new MockElement("#text", {});
      node._textParts = [String(text)];
      return node;
    },
    addEventListener(type, fn) {
      if (!docListeners[type]) docListeners[type] = [];
      docListeners[type].push(fn);
    },
  };

  const sandbox = {
    window: null,
    document: documentObj,
    location: locationObj,
    history: historyObj,
    navigator: { onLine: false, userAgent: "node-vm" },
    devicePixelRatio: 1,
    innerWidth: 1366,
    innerHeight: 850,
    localStorage: {
      getItem: k => (storageMap.has(String(k)) ? storageMap.get(String(k)) : null),
      setItem: (k, v) => { storageMap.set(String(k), String(v)); },
      removeItem: k => { storageMap.delete(String(k)); },
    },
    addEventListener() {},
    removeEventListener() {},
    requestAnimationFrame: fn => {
      const id = timerIdSeq++;
      scheduledTimers.push({ id, fn, ms: 16, cleared: false, interval: false });
      return id;
    },
    cancelAnimationFrame(id) {
      const t = scheduledTimers.find(x => x.id === id);
      if (t) t.cleared = true;
    },
    performance: { now: () => 0 },
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    URL: URLWrapper,
    URLSearchParams,
    Blob: MockBlob,
    AudioContext: MockAudioContext,
    webkitAudioContext: MockAudioContext,
    console,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Float32Array,
    Float64Array,
    Int16Array,
    Uint8Array,
    Uint8ClampedArray,
    ArrayBuffer,
    DataView,
    setTimeout(fn, ms) {
      const id = timerIdSeq++;
      scheduledTimers.push({ id, fn, ms, cleared: false, interval: false });
      return id;
    },
    clearTimeout(id) {
      const t = scheduledTimers.find(x => x.id === id);
      if (t) t.cleared = true;
    },
    setInterval(fn, ms) {
      const id = timerIdSeq++;
      scheduledTimers.push({ id, fn, ms, cleared: false, interval: true });
      return id;
    },
    clearInterval(id) {
      const t = scheduledTimers.find(x => x.id === id);
      if (t) t.cleared = true;
    },
  };
  sandbox.window = sandbox;

  return {
    sandbox,
    documentObj,
    allElements,
    getLiveElements,
    byId,
    canvasLogs,
    audioPlayCalls,
    webAudioStartCalls,
    createdBlobs,
    scheduledTimers,
    flushTimeouts() {
      for (const t of scheduledTimers) {
        if (!t.cleared && !t.interval) {
          t.cleared = true;
          t.fn();
        }
      }
    },
  };
}

function extractInlineScripts(html) {
  const scripts = [];
  const re = /<script([^>]*)>([\s\S]*?)<\/script>/gi;
  let m;
  while ((m = re.exec(html)) !== null) {
    scripts.push({ attrs: parseAttributes(m[1]), code: m[2] });
  }
  return scripts;
}

function assertWavHeaderAndBounds(bytes, expectedSampleRate, expectedChannels, label) {
  assert.ok(types.isUint8Array(bytes), `${label}: WAV must be Uint8Array`);
  assert.ok(bytes.byteLength > 44, `${label}: WAV byte length must exceed 44-byte header`);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const str = (off, len) => String.fromCharCode(...bytes.slice(off, off + len));
  assert.equal(str(0, 4), "RIFF", `${label}: missing RIFF header`);
  assert.equal(str(8, 4), "WAVE", `${label}: missing WAVE header`);
  assert.equal(str(12, 4), "fmt ", `${label}: missing fmt chunk`);
  assert.equal(view.getUint16(20, true), 1, `${label}: PCM format must be 1`);
  assert.equal(view.getUint16(22, true), expectedChannels, `${label}: channel count mismatch`);
  assert.equal(view.getUint32(24, true), expectedSampleRate, `${label}: sample rate mismatch`);
  assert.equal(view.getUint16(34, true), 16, `${label}: bit depth must be 16`);
  assert.equal(str(36, 4), "data", `${label}: missing data chunk`);
  const dataLen = view.getUint32(40, true);
  assert.equal(dataLen, bytes.byteLength - 44, `${label}: data chunk size mismatch`);
}

function peakAbs(arr) {
  let mx = 0;
  for (let i = 0; i < arr.length; i++) {
    const a = Math.abs(arr[i]);
    if (a > mx) mx = a;
  }
  return mx;
}

function checkStaticPolicy(lab, html) {
  // 1. Zero external CDN <script> or <link> tags
  const extScriptRe = /<script[^>]*\bsrc\s*=\s*["']?(?:https?:|\/\/)/i;
  const extLinkRe = /<link[^>]*\bhref\s*=\s*["']?(?:https?:|\/\/)/i;
  const cssImportRe = /@import\s+(?:url\()?["']?(?:https?:|\/\/)/i;
  assert.ok(!extScriptRe.test(html), `${lab.id}: external <script src> CDN link forbidden`);
  assert.ok(!extLinkRe.test(html), `${lab.id}: external <link href> CDN link forbidden`);
  assert.ok(!cssImportRe.test(html), `${lab.id}: external CSS @import forbidden`);

  const isAllowedOfflineAudioSrc = rawSrc => (
    /^(?:\.\.\/|\.\/)?(?:\.\.\/)*audio\/v2\/[^?#]+\.wav(?:[?#]|$)/i.test(rawSrc) ||
    /^(?:\.\.\/|\.\/)?(?:\.\.\/)*audio\/real_voice\/[^?#]+\.wav(?:[?#]|$)/i.test(rawSrc) ||
    /^(?:\.\.\/|\.\/)?(?:\.\.\/)*audio\/real_bench\/[^?#]+\.(?:ogg|opus|wav)(?:[?#]|$)/i.test(rawSrc) ||
    /^(?:\.\.\/|\.\/)?(?:\.\.\/)*audio\/v4_real\/[^?#]+\.(?:wav|ogg|opus|flac|mp3)(?:[?#]|$)/i.test(rawSrc) ||
    /\.(?:wav|ogg|opus)(?:[?#]|$)/i.test(rawSrc)
  );

  // 2. Zero autoplay on <audio>/<video> & verify static Audio Pack v2 WAV and real_bench/*.ogg paths exist on disk
  const mediaTags = html.match(/<(?:audio|video)\b[^>]*>/gi) || [];
  let v2WavCount = 0;
  let realBenchOggCount = 0;
  for (const tag of mediaTags) {
    assert.ok(!/\bautoplay\b/i.test(tag), `${lab.id}: forbidden autoplay attribute in ${tag}`);
    const attrs = parseAttributes(tag.replace(/^<(?:audio|video)\b/i, "").replace(/\/?>$/, ""));
    if (attrs.src) {
      assert.ok(!/^(?:https?:|\/\/)/i.test(attrs.src), `${lab.id}: external audio src forbidden: ${attrs.src}`);
      assert.ok(isAllowedOfflineAudioSrc(attrs.src), `${lab.id}: unsupported offline audio src format: ${attrs.src}`);
      assert.equal(attrs.preload, "none", `${lab.id}: static <audio src="${attrs.src}"> must set preload="none"`);
      assert.ok("controls" in attrs, `${lab.id}: static <audio src="${attrs.src}"> must include controls`);
      const cleanPath = attrs.src.split(/[?#]/)[0];
      assert.ok(existsSync(fileUrl(cleanPath)), `${lab.id}: missing static audio file ${attrs.src}`);
      if (cleanPath.startsWith("../../audio/v2/")) v2WavCount++;
      if (cleanPath.startsWith("../../audio/real_bench/") && /\.ogg$/i.test(cleanPath)) realBenchOggCount++;
    }
  }
  const sourceTags = html.match(/<source\b[^>]*>/gi) || [];
  for (const tag of sourceTags) {
    const attrs = parseAttributes(tag.replace(/^<source\b/i, "").replace(/\/?>$/, ""));
    if (attrs.src) {
      assert.ok(!/^(?:https?:|\/\/)/i.test(attrs.src), `${lab.id}: external <source src> forbidden: ${attrs.src}`);
      assert.ok(isAllowedOfflineAudioSrc(attrs.src), `${lab.id}: unsupported offline <source src> format: ${attrs.src}`);
      const cleanPath = attrs.src.split(/[?#]/)[0];
      assert.ok(existsSync(fileUrl(cleanPath)), `${lab.id}: missing static audio source ${attrs.src}`);
      if (cleanPath.startsWith("../../audio/v2/")) v2WavCount++;
      if (cleanPath.startsWith("../../audio/real_bench/") && /\.ogg$/i.test(cleanPath)) realBenchOggCount++;
    }
  }
  if (lab.hasV2Audio) {
    assert.ok(v2WavCount >= 3, `${lab.id}: expected >=3 Audio Pack v2 WAV references, found ${v2WavCount}`);
  }
  if (lab.hasRealBenchAudio) {
    assert.ok(realBenchOggCount >= 1, `${lab.id}: expected >=1 assets/audio/real_bench/*.ogg reference, found ${realBenchOggCount}`);
  }
  assert.ok(!/class="[^"]*\bguide-card\b[^"]*\bhide-in-embed\b[^"]*"/i.test(html), `${lab.id}: .guide-card must NOT have .hide-in-embed`);

  // 3. Visible volume-safety notice for audio / WebAudio labs
  if (lab.hasAudio) {
    assert.ok(/class="[^"]*\bvol-warn\b[^"]*"/.test(html), `${lab.id}: missing visible .vol-warn volume-safety notice`);
  }

  // 3b. Offline local assets: lab_core.css & lab_core.js must be referenced & exist locally
  assert.ok(/<link[^>]*\bhref\s*=\s*["'](?:\.\/)?lab_core\.css["'][^>]*>/i.test(html), `${lab.id}: missing local <link href="lab_core.css">`);
  assert.ok(/<script[^>]*\bsrc\s*=\s*["'](?:\.\/)?lab_core\.js["'][^>]*>/i.test(html), `${lab.id}: missing local <script src="lab_core.js">`);
  assert.ok(existsSync(fileUrl("lab_core.css")), "Missing assets/readme/lab/lab_core.css");
  assert.ok(existsSync(fileUrl("lab_core.js")), "Missing assets/readme/lab/lab_core.js");

  // 4. Consistent back-link pill & top navigation
  assert.ok(/<nav[^>]*id="topNav"[^>]*>/i.test(html), `${lab.id}: missing <nav id="topNav">`);
  assert.ok(/<a[^>]*class="[^"]*\bback-pill\b[^"]*"[^>]*data-site-page="index\.html"[^>]*>/i.test(html), `${lab.id}: missing back-link pill pointing to index.html`);

  // 5. Responsive non-squished <canvas> CSS contract (zero fixed pixel canvas height, explicit aspect-ratio)
  const styleMatch = html.match(/<style[^>]*>([\s\S]*?)<\/style>/i);
  const styleCss = styleMatch ? styleMatch[1] : "";
  const canvasTags = [...html.matchAll(/<canvas\b([^>]*)>/gi)];
  if (canvasTags.length > 0) {
    assert.ok(
      !/canvas\s*\{[^}]*\bheight\s*:\s*\d+px/i.test(styleCss),
      `${lab.id}: forbidden fixed pixel canvas height in CSS (causes anamorphic squishing)`
    );
    assert.ok(
      /canvas\s*\{[^}]*\bheight\s*:\s*auto\b/i.test(styleCss),
      `${lab.id}: canvas CSS must set height:auto`
    );
    assert.ok(
      /\baspect-ratio\s*:/i.test(styleCss),
      `${lab.id}: canvas CSS must declare explicit aspect-ratio matching native buffer`
    );
    if (lab.id === "lab01" || lab.id === "lab02") {
      assert.ok(
        /class="[^"]*\bcanvas-scroll\b[^"]*"/.test(html),
        `${lab.id}: wide canvas must be wrapped in .canvas-scroll for mobile readability without page overflow`
      );
    }
  }

  // 6. Embedded <script id="lab-model"> + syntax check all inline scripts
  const scripts = extractInlineScripts(html);
  assert.ok(scripts.length >= 2, `${lab.id}: expected separate lab-model and UI inline <script> blocks`);
  const modelScript = scripts.find(s => s.attrs.id === "lab-model");
  assert.ok(modelScript, `${lab.id}: missing <script id="lab-model">`);
  for (let i = 0; i < scripts.length; i++) {
    new vm.Script(scripts[i].code, { filename: `${lab.file}#script${i}` });
  }
  return { scripts, modelScript };
}

function collectEnglishCjkViolations(dom, stageLabel) {
  const issues = [];
  if (CJK_RE.test(dom.documentObj.title)) {
    issues.push(`[${stageLabel}] document.title has CJK: "${dom.documentObj.title}"`);
  }
  if (dom.documentObj.documentElement.lang !== "en") {
    issues.push(`[${stageLabel}] <html lang> expected "en", got "${dom.documentObj.documentElement.lang}"`);
  }

  for (const el of dom.getLiveElements()) {
    if (el.tag === "script" || el.tag === "style" || el.tag === "noscript" || el.tag === "title" || el.tag === "head" || el.tag === "html" || el.tag === "body" || el.tag === "main") {
      continue;
    }
    if (el.id === "langBtn") {
      if (el.textContent !== "简体中文" || el.lang !== "zh-CN") {
        issues.push(`[${stageLabel}] #langBtn in EN mode should be "简体中文" (lang="zh-CN"), got "${el.textContent}" (lang="${el.lang}")`);
      }
      continue;
    }
    for (const attrName of ["aria-label", "title", "placeholder"]) {
      const val = el.getAttribute(attrName);
      if (val && CJK_RE.test(val)) {
        issues.push(`[${stageLabel}] <${el.tag} id="${el.id}"> ${attrName} has CJK: "${val}"`);
      }
    }
    // Check direct own text / innerHTML of leaf or updated nodes
    const ownText = el._innerHTML !== null ? stripTags(el._innerHTML) : el._textParts.join("").trim();
    if (ownText && CJK_RE.test(ownText)) {
      issues.push(`[${stageLabel}] <${el.tag} id="${el.id}" data-i18n="${el.dataset.i18n || ""}"> text has CJK: "${ownText.slice(0, 80)}"`);
    }
  }

  for (const entry of dom.canvasLogs) {
    if (CJK_RE.test(entry.text)) {
      issues.push(`[${stageLabel}] canvas#${entry.canvasId} ${entry.op} has CJK: "${entry.text}"`);
    }
  }
  return issues;
}

function verifyBilingualDomAndInteractions(lab, html, scripts) {
  const dom = buildMockDom(html, { lang: "en", fileName: lab.file });
  const ctx = vm.createContext(dom.sandbox);
  vm.runInContext(LAB_CORE_JS, ctx, { filename: "lab_core.js" });
  for (let i = 0; i < scripts.length; i++) {
    if (scripts[i].attrs.src) continue;
    vm.runInContext(scripts[i].code, ctx, { filename: `${lab.file}#script${i}` });
  }
  const switcher = dom.byId.get("labToolSwitcher");
  assert.ok(switcher, `${lab.id}: #labToolSwitcher not auto-mounted`);
  const expectedSwitcherLen = typeof ctx.LabCore?.getActiveTools === "function"
    ? ctx.LabCore.getActiveTools().length
    : EXPECTED_TOOL_COUNT;
  assert.equal(switcher.querySelectorAll("option[data-tool-id]").length, expectedSwitcherLen, `${lab.id}: expected ${expectedSwitcherLen} switcher options`);
  const overviewLink = dom.byId.get("labOverviewLink");
  assert.ok(overviewLink, `${lab.id}: #labOverviewLink not auto-mounted`);
  assert.equal(overviewLink.getAttribute("href"), "../../../site_en/labs.html", `${lab.id}: EN overview href mismatch`);

  // Zero autoplay during init!
  assert.equal(dom.audioPlayCalls.length, 0, `${lab.id}: audio.play() called during init`);
  assert.equal(dom.webAudioStartCalls.length, 0, `${lab.id}: AudioContext oscillator started during init`);

  // Verify back-link pill & all site links point to ../../../site_en/
  const siteLinks = dom.documentObj.querySelectorAll("a[data-site-page]");
  assert.ok(siteLinks.length >= lab.sitePages.length, `${lab.id}: expected >= ${lab.sitePages.length} [data-site-page] links`);
  const backPill = siteLinks.find(a => a.dataset.sitePage === "index.html");
  assert.ok(backPill, `${lab.id}: missing index.html back pill`);
  assert.equal(backPill.getAttribute("href"), "../../../site_en/index.html", `${lab.id}: EN back-pill href mismatch`);
  assert.equal(backPill.textContent.trim(), "← English Site", `${lab.id}: EN back-pill label mismatch`);
  for (const a of siteLinks) {
    assert.ok(a.getAttribute("href").startsWith("../../../site_en/"), `${lab.id}: link ${a.dataset.sitePage} did not switch to site_en`);
  }

  const allIssues = [];
  allIssues.push(...collectEnglishCjkViolations(dom, "init"));

  // Exercise EVERY mode / counterexample / interactive button in EN mode and re-check canvas + DOM!
  const clickAll = selector => {
    for (const el of dom.documentObj.querySelectorAll(selector)) {
      dom.canvasLogs.length = 0;
      el.click();
      allIssues.push(...collectEnglishCjkViolations(dom, `click:${selector}:${el.id || el.textContent.slice(0, 20)}`));
    }
  };
  const toggleCheckbox = id => {
    const el = dom.byId.get(id);
    if (!el) return;
    for (const val of [true, false]) {
      dom.canvasLogs.length = 0;
      el.checked = val;
      el.dispatchEvent("change");
      allIssues.push(...collectEnglishCjkViolations(dom, `toggle:${id}=${val}`));
    }
  };
  const setRange = (id, values) => {
    const el = dom.byId.get(id);
    if (!el) return;
    for (const v of values) {
      dom.canvasLogs.length = 0;
      el.value = String(v);
      el.dispatchEvent("input");
      allIssues.push(...collectEnglishCjkViolations(dom, `range:${id}=${v}`));
    }
  };

  if (lab.id === "lab01") {
    clickAll("button[data-q]");
    toggleCheckbox("toneToggle");
    // Trigger key counterexample explicitly: tonal=true + Q=1
    const q1 = dom.documentObj.querySelectorAll("button[data-q]").find(b => b.dataset.q === "1");
    const tt = dom.byId.get("toneToggle");
    dom.canvasLogs.length = 0;
    tt.checked = true; tt.dispatchEvent("change");
    q1.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "ce:tonal+Q1"));
  } else if (lab.id === "lab02") {
    clickAll("button[data-mode]");
    clickAll("button[data-dur]");
    toggleCheckbox("ceToggle");
    dom.byId.get("stepBtn")?.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "stepBtn"));
    dom.byId.get("playBtn")?.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "playBtn:on"));
    dom.byId.get("playBtn")?.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "playBtn:off"));
  } else if (lab.id === "lab03") {
    clickAll("button[data-mode]");
    clickAll("button.chip[data-nfe]");
    setRange("cfgRange", [1.0, 2.0, 8.0]);
    toggleCheckbox("ceCfgToggle");
    toggleCheckbox("ceCollapseToggle");
    dom.byId.get("refToggle")?.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "refToggle"));
    dom.byId.get("refToggle")?.click();
    // Merged Sim-14 tabs (MDLM + Sigma-VAE)
    dom.canvasLogs.length = 0;
    dom.byId.get("tab-mdlm")?.click();
    assert.equal(dom.byId.get("tab-mdlm").getAttribute("aria-selected"), "true", "lab03: tab-mdlm failed to activate");
    assert.equal(dom.byId.get("panel-mdlm").hidden, false, "lab03: panel-mdlm failed to show");
    dom.byId.get("ceOneStepBtn")?.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "tab:mdlm"));
    dom.canvasLogs.length = 0;
    dom.byId.get("tab-sigma")?.click();
    assert.equal(dom.byId.get("tab-sigma").getAttribute("aria-selected"), "true", "lab03: tab-sigma failed to activate");
    assert.equal(dom.byId.get("panel-sigma").hidden, false, "lab03: panel-sigma failed to show");
    dom.byId.get("ceUnstableBtn2")?.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "tab:sigma"));
    dom.byId.get("tab-flow")?.click();
  } else if (lab.id === "lab04") {
    for (const modeBtn of dom.documentObj.querySelectorAll("button[data-mode]")) {
      modeBtn.click();
      for (const cafe of [false, true]) {
        const ct = dom.byId.get("cafeToggle");
        ct.checked = cafe; ct.dispatchEvent("change");
        dom.byId.get("runBtn").click();
        dom.flushTimeouts();
        dom.byId.get("bargeBtn").click();
        allIssues.push(...collectEnglishCjkViolations(dom, `run+barge:${modeBtn.dataset.mode}:cafe=${cafe}`));
      }
    }
    // Merged Sim-18 tab (Full-Duplex 5-Architecture Timeline Microscope)
    dom.canvasLogs.length = 0;
    dom.byId.get("tab-microscope")?.click();
    assert.equal(dom.byId.get("tab-microscope").getAttribute("aria-selected"), "true", "lab04: tab-microscope failed to activate");
    assert.equal(dom.byId.get("panel-microscope").hidden, false, "lab04: panel-microscope failed to show");
    dom.byId.get("scnBackchannel")?.click();
    dom.byId.get("ceNoAecLoop")?.click();
    dom.byId.get("microResetBtn")?.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "tab:microscope"));
    dom.byId.get("tab-v2v")?.click();
  } else if (lab.id === "lab05") {
    // Verify 4 accessible ARIA tabs & default active Tab 1 (WER Reward Hacking Audition)
    const tabIds = ["wer", "grpo", "gspo", "diffro"];
    const tabs = tabIds.map(id => dom.byId.get(`tab-${id}`));
    const panels = tabIds.map(id => dom.byId.get(`panel-${id}`));
    assert.ok(tabs.every(Boolean) && panels.every(Boolean), "lab05: missing 1 or more of the 4 ARIA tabs/panels");
    assert.equal(tabs[0].getAttribute("aria-selected"), "true", "lab05: Tab 1 (wer) must be default active");
    assert.equal(panels[0].hidden, false, "lab05: panel-wer must be visible by default");
    for (let i = 1; i < 4; i++) {
      assert.equal(tabs[i].getAttribute("aria-selected"), "false", `lab05: tab-${tabIds[i]} must start inactive`);
      assert.equal(panels[i].hidden, true, `lab05: panel-${tabIds[i]} must start hidden`);
    }

    const paretoLabels = dom.canvasLogs.filter(x => x.canvasId === "paretoCanvas").map(x => x.text);
    assert.ok(paretoLabels.some(t => t.includes("Simulated WER")));
    assert.ok(!paretoLabels.some(t => /MOS/.test(t)));

    // Click through all 4 tabs and verify ARIA states, zero CJK, and non-killing audio
    const blobsBeforeTabs = dom.createdBlobs.length;
    for (let i = 0; i < 4; i++) {
      dom.canvasLogs.length = 0;
      tabs[i].click();
      assert.equal(tabs[i].getAttribute("aria-selected"), "true", `lab05: tab-${tabIds[i]} failed to activate`);
      assert.equal(panels[i].hidden, false, `lab05: panel-${tabIds[i]} failed to show`);
      allIssues.push(...collectEnglishCjkViolations(dom, `tab:${tabIds[i]}`));
    }
    assert.equal(dom.createdBlobs.length, blobsBeforeTabs, "lab05: switching tabs must NOT rebuild/interrupt audio");

    // Exercise controls in Tabs 2, 3, 4 and verify non-killing audio
    tabs[1].click();
    setRange("sigRange", [0]);
    assert.equal(dom.byId.get("outCol").textContent, "0.78125%");
    assert.equal(dom.byId.get("outEff").textContent, "99.21875%");
    assert.equal(dom.byId.get("outAdv").textContent, "0.000");
    assert.ok(dom.canvasLogs.some(x => x.canvasId === "grpoCanvas" && x.text.includes("0.78125%")));
    clickAll("button[data-g]");
    setRange("pRange", [0.0, 0.5, 1.0]);
    setRange("sigRange", [0.0, 0.24]);
    tabs[2].click();
    clickAll("button[data-clip]");
    clickAll("button[data-seqlen]");
    setRange("jitRange", [5, 10, 15]);
    tabs[3].click();
    clickAll("button[data-tg]");
    setRange("tgRange", [0.05, 0.1, 0.5, 1.0, 3.0]);
    assert.equal(dom.createdBlobs.length, blobsBeforeTabs, "lab05: unrelated non-audio sliders must NOT rebuild/kill audio");

    // Exercise Tab 1 controls & DuplexPO bonus extension
    tabs[0].click();
    setRange("proRange", [0.0, 0.8]);
    toggleCheckbox("maskToggle");
    setRange("fcdrRange", [0.0, 1.5]);
    dom.byId.get("abRefBtn")?.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "abRef"));
    dom.byId.get("abPolicyBtn")?.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "abPolicy"));

    // Verify Counterexample auto-switch: CE-A -> Tab 2 (grpo), CE-B -> Tab 1 (wer)
    dom.canvasLogs.length = 0;
    dom.byId.get("ceABtn")?.click();
    assert.equal(dom.byId.get("tab-grpo").getAttribute("aria-selected"), "true", "lab05: CE-A must auto-switch to Tab 2 (grpo)");
    assert.equal(dom.byId.get("panel-grpo").hidden, false, "lab05: CE-A must reveal panel-grpo");
    allIssues.push(...collectEnglishCjkViolations(dom, "ceA"));

    dom.canvasLogs.length = 0;
    dom.byId.get("ceBBtn")?.click();
    assert.equal(dom.byId.get("tab-wer").getAttribute("aria-selected"), "true", "lab05: CE-B must auto-switch to Tab 1 (wer)");
    assert.equal(dom.byId.get("panel-wer").hidden, false, "lab05: CE-B must reveal panel-wer");
    allIssues.push(...collectEnglishCjkViolations(dom, "ceB"));
    dom.byId.get("resetBtn")?.click();
  } else if (lab.id === "lab06") {
    // Verify 2 accessible ARIA tabs (6A default active, 6B spatial)
    const tab6a = dom.byId.get("tab-6a");
    const tab6b = dom.byId.get("tab-6b");
    const panel6a = dom.byId.get("panel-6a");
    const panel6b = dom.byId.get("panel-6b");
    assert.ok(tab6a && tab6b && panel6a && panel6b, "lab06: missing ARIA tabs 6A/6B or panels");
    assert.equal(tab6a.getAttribute("aria-selected"), "true", "lab06: Tab 6A must be default active");
    assert.equal(panel6a.hidden, false, "lab06: panel-6a must be visible by default");
    assert.equal(tab6b.getAttribute("aria-selected"), "false", "lab06: Tab 6B must start inactive");
    assert.equal(panel6b.hidden, true, "lab06: panel-6b must start hidden");

    const chartText = dom.canvasLogs.filter(x => x.canvasId === "quantCanvas").map(x => x.text);
    assert.ok(chartText.some(t => t.includes("50k")));
    for (const label of ["2.99", "2.74", "2.32"]) assert.ok(chartText.includes(label));
    for (const label of ["3.21", "3.16", "4b-ext"]) assert.ok(!chartText.includes(label));

    // Exercise Tab 6A controls + interactive kurtosis slider (must NOT rebuild audio!)
    const blobsBefore6aNonAudio = dom.createdBlobs.length;
    clickAll("button[data-model]");
    clickAll("button[data-llm]");
    clickAll("button[data-enc]");
    clickAll("button[data-kurt]");
    setRange("kurtRange", [1.0, 7.0, 12.0]);
    assert.equal(dom.createdBlobs.length, blobsBefore6aNonAudio, "lab06: LLM/Encoder/Kurtosis controls must NOT rebuild/kill audio");
    clickAll("button[data-voc]");

    // Switch to Tab 6B & exercise FOA spatial controls (slider drag 'input' must not spam WAV rebuilds)
    dom.canvasLogs.length = 0;
    tab6b.click();
    assert.equal(tab6b.getAttribute("aria-selected"), "true", "lab06: Tab 6B failed to activate");
    assert.equal(panel6b.hidden, false, "lab06: panel-6b failed to show");
    allIssues.push(...collectEnglishCjkViolations(dom, "tab:6b"));

    clickAll("button[data-spatial]");
    for (const az of ["90", "-45", "135", "180"]) {
      const btn = dom.documentObj.querySelectorAll("button[data-az]").find(b => b.dataset.az === az);
      if (btn) {
        dom.canvasLogs.length = 0;
        btn.click();
        allIssues.push(...collectEnglishCjkViolations(dom, `az:${az}`));
      }
    }
    const foaBtn = dom.documentObj.querySelectorAll("button[data-spatial]").find(b => b.dataset.spatial === "foa");
    if (foaBtn) foaBtn.click();
    const foaPlayer = dom.byId.get("foaPlayer");
    assert.ok(foaPlayer, "lab06: missing #foaPlayer");
    const srcBeforeDrag = foaPlayer.getAttribute("src");
    setRange("azRange", [45, -90]);
    setRange("elRange", [30]);
    assert.equal(foaPlayer.getAttribute("src"), srcBeforeDrag, "lab06: dragging azRange/elRange (input) must NOT switch audio mid-drag");
    dom.byId.get("azRange").dispatchEvent("change");
    const srcAfterDrag = foaPlayer.getAttribute("src");
    assert.notEqual(srcAfterDrag, srcBeforeDrag, "lab06: releasing azRange (change) should switch to right-ear real binaural clip");
    assert.ok(existsSync(fileUrl(srcAfterDrag)), `lab06: missing switched FOA audio clip ${srcAfterDrag}`);
    assert.equal(dom.createdBlobs.length, 0, "lab06: must load real local audio clips with zero synthesized WAV Blobs");

    // Verify MANDATORY Counterexample Auto-Switch:
    // From Tab 6A -> clicking CE-B MUST auto-switch to Tab 6B; then clicking CE-A MUST auto-switch to Tab 6A!
    tab6a.click();
    assert.equal(tab6a.getAttribute("aria-selected"), "true");
    dom.canvasLogs.length = 0;
    dom.byId.get("ceBBtn")?.click();
    assert.equal(tab6b.getAttribute("aria-selected"), "true", "lab06: clicking Counterexample B MUST auto-switch to Tab 6B");
    assert.equal(panel6b.hidden, false, "lab06: Counterexample B must reveal panel-6b");
    assert.equal(panel6a.hidden, true, "lab06: Counterexample B must hide panel-6a");
    allIssues.push(...collectEnglishCjkViolations(dom, "ceB:autoswitch-6b"));

    dom.canvasLogs.length = 0;
    dom.byId.get("ceABtn")?.click();
    assert.equal(tab6a.getAttribute("aria-selected"), "true", "lab06: clicking Counterexample A MUST auto-switch to Tab 6A");
    assert.equal(panel6a.hidden, false, "lab06: Counterexample A must reveal panel-6a");
    assert.equal(panel6b.hidden, true, "lab06: Counterexample A must hide panel-6b");
    allIssues.push(...collectEnglishCjkViolations(dom, "ceA:autoswitch-6a"));
    // Verify live WebAudio spatial panning toggle works on click (zero init autoplay already checked)
    tab6b.click();
    const liveSpatialBtn = dom.byId.get("btnLiveSpatialAudio");
    assert.ok(liveSpatialBtn, "lab06: missing #btnLiveSpatialAudio");
    liveSpatialBtn.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "liveSpatial:on"));
    liveSpatialBtn.click();
    allIssues.push(...collectEnglishCjkViolations(dom, "liveSpatial:off"));
    dom.byId.get("resetBtn")?.click();
  }

  if (["lab01", "lab03", "lab05", "lab06"].includes(lab.id)) {
    assert.equal(dom.createdBlobs.length, 0, `${lab.id}: must not create synthetic WAV Blobs (real local audio required)`);
  }

  assert.equal(allIssues.length, 0, `${lab.id}: stray CJK detected in ?lang=en mode:\n  - ${allIssues.join("\n  - ")}`);

  // Test interactive ZH <-> EN toggle round-trip
  const langBtn = dom.byId.get("langBtn");
  langBtn.click(); // EN -> ZH
  assert.equal(dom.documentObj.documentElement.lang, "zh-CN", `${lab.id}: toggle to ZH failed`);
  assert.equal(backPill.getAttribute("href"), "../../../site/index.html", `${lab.id}: ZH back-pill href mismatch`);
  assert.equal(backPill.textContent.trim(), "← 中文课程站", `${lab.id}: ZH back-pill label mismatch`);
  assert.equal(langBtn.textContent, "English", `${lab.id}: ZH langBtn text mismatch`);

  // Exercise all tabs & counterexample auto-switch in ZH mode as well (lab05 & lab06)
  if (lab.id === "lab05") {
    for (const id of ["wer", "grpo", "gspo", "diffro"]) {
      dom.byId.get(`tab-${id}`).click();
      assert.equal(dom.byId.get(`tab-${id}`).getAttribute("aria-selected"), "true", `lab05 ZH: tab-${id} failed`);
    }
    dom.byId.get("ceABtn").click();
    assert.equal(dom.byId.get("tab-grpo").getAttribute("aria-selected"), "true", "lab05 ZH: CE-A must switch to grpo");
    dom.byId.get("ceBBtn").click();
    assert.equal(dom.byId.get("tab-wer").getAttribute("aria-selected"), "true", "lab05 ZH: CE-B must switch to wer");
    dom.byId.get("resetBtn").click();
  } else if (lab.id === "lab06") {
    dom.byId.get("tab-6a").click();
    dom.byId.get("ceBBtn").click();
    assert.equal(dom.byId.get("tab-6b").getAttribute("aria-selected"), "true", "lab06 ZH: CE-B must switch to 6B");
    dom.byId.get("ceABtn").click();
    assert.equal(dom.byId.get("tab-6a").getAttribute("aria-selected"), "true", "lab06 ZH: CE-A must switch to 6A");
    dom.byId.get("resetBtn").click();
  }

  dom.canvasLogs.length = 0;
  langBtn.click(); // ZH -> EN
  const roundTripIssues = collectEnglishCjkViolations(dom, "roundtrip:ZH->EN");
  assert.equal(roundTripIssues.length, 0, `${lab.id}: stray CJK after ZH->EN toggle:\n  - ${roundTripIssues.join("\n  - ")}`);
  assert.equal(backPill.getAttribute("href"), "../../../site_en/index.html", `${lab.id}: roundtrip EN back-pill href mismatch`);

  // Verify ?embed=1 (and ?tab=... when applicable) does not mount #labToolSwitcher and activates <html class="lab-embed">
  const embedQuery = lab.focusTabCheck ? `embed=1&tab=${lab.focusTabCheck.query}` : "embed=1";
  const embedDom = buildMockDom(html, { lang: "en", fileName: lab.file, extraQuery: embedQuery });
  const embedCtx = vm.createContext(embedDom.sandbox);
  vm.runInContext(LAB_CORE_JS, embedCtx, { filename: "lab_core.js" });
  for (let i = 0; i < scripts.length; i++) {
    if (scripts[i].attrs.src) continue;
    vm.runInContext(scripts[i].code, embedCtx, { filename: `${lab.file}#embed-script${i}` });
  }
  assert.equal(embedDom.byId.get("labToolSwitcher"), undefined, `${lab.id}: #labToolSwitcher must not mount in ?embed=1 mode`);
  assert.ok(embedDom.documentObj.documentElement.classList.contains("lab-embed"), `${lab.id}: <html class="lab-embed"> must be active in ?embed=1 mode`);
  if (lab.focusTabCheck) {
    const fTab = embedDom.byId.get(lab.focusTabCheck.tabId);
    const fPanel = embedDom.byId.get(lab.focusTabCheck.panelId);
    assert.ok(fTab && fPanel, `${lab.id}: missing focus target ${lab.focusTabCheck.tabId}/${lab.focusTabCheck.panelId}`);
    assert.equal(fTab.getAttribute("aria-selected"), "true", `${lab.id}: ?tab=${lab.focusTabCheck.query} did not activate ${lab.focusTabCheck.tabId}`);
    assert.equal(fPanel.hidden, false, `${lab.id}: ?tab=${lab.focusTabCheck.query} did not reveal ${lab.focusTabCheck.panelId}`);
  }

  // Verify ?lang=en-US normalizes cleanly to English with 0 CJK leaks
  const enUsDom = buildMockDom(html, { lang: "en-US", fileName: lab.file });
  const enUsCtx = vm.createContext(enUsDom.sandbox);
  vm.runInContext(LAB_CORE_JS, enUsCtx, { filename: "lab_core.js" });
  for (let i = 0; i < scripts.length; i++) {
    if (scripts[i].attrs.src) continue;
    vm.runInContext(scripts[i].code, enUsCtx, { filename: `${lab.file}#en-us-script${i}` });
  }
  const enUsIssues = collectEnglishCjkViolations(enUsDom, "init:en-US");
  assert.equal(enUsIssues.length, 0, `${lab.id}: stray CJK detected in ?lang=en-US mode:\n  - ${enUsIssues.join("\n  - ")}`);
}

function verifyLabModelInvariants(lab, modelScript) {
  const M = vm.runInNewContext(`${modelScript.code}\n${lab.modelVar};`, {}, { filename: `${lab.file}#lab-model` });
  assert.ok(M && typeof M === "object", `${lab.id}: ${lab.modelVar} export missing`);

  if (lab.id === "lab01") {
    assert.equal(M.generateReferenceSpeech, undefined, "lab01: synthetic speech generator must be removed");
    assert.equal(M.encodeWav16Bytes, undefined, "lab01: synthetic WAV Blob encoder must be removed");
    // 1. RVQ SNR strict monotonicity across Q = 1, 2, 4, 8, 0 (PCM)
    for (const tonal of [false, true]) {
      const qs = [1, 2, 4, 8, 0];
      const runs = qs.map(q => ({ q, ...M.analyzeQuantization(q, tonal) }));
      for (let i = 1; i < runs.length; i++) {
        assert.ok(
          runs[i].snrDb > runs[i - 1].snrDb,
          `lab01: SNR must strictly increase with Q (tonal=${tonal}, Q=${runs[i - 1].q} -> ${runs[i].q}: ${runs[i - 1].snrDb} -> ${runs[i].snrDb})`
        );
      }
      assert.equal(runs[runs.length - 1].snrDb, Infinity, "lab01: PCM ref SNR must be Infinity");
      for (const r of runs) {
        assert.equal(r.exportGain, M.EXPORT_GAIN, "lab01: shared export gain mismatch");
        const pk = peakAbs(r.pcm);
        assert.ok(pk > 0.1 && pk < 0.95, `lab01: Q=${r.q} tonal=${tonal} unexpected peak=${pk.toFixed(4)}`);
      }
    }
    // 2. Mandarin 4-tone Q=1 counterexample: pitch collapses to <=2 levels & SNR penalty
    const ce = M.analyzeQuantization(1, true);
    const fixed = M.analyzeQuantization(1, true, true);
    assert.equal(fixed.bps, 25 * 3);
    assert.equal(M.analyzeQuantization(8, true, true).bps, 25 * 8 * 3);
    assert.equal(fixed.snrDb, ce.snrDb);
    assert.deepEqual(fixed.f0Rec, ce.f0Rec);
    assert.ok(fixed.pcm.some((x, i) => Math.abs(x - ce.pcm[i]) > 0.001));
    const nonTonalQ1 = M.analyzeQuantization(1, false);
    const uniqF0 = new Set(Array.from(ce.f0Rec).map(v => v.toFixed(3)));
    assert.ok(uniqF0.size <= 2, `lab01: Q=1 tonal F0 should collapse to <=2 levels, got ${uniqF0.size}`);
    assert.ok(ce.snrDb < nonTonalQ1.snrDb, "lab01: tonal Q=1 should have lower SNR than non-tonal Q=1");
    assert.ok(ce.f0Keep < 65, `lab01: tonal Q=1 f0Keep should collapse (<65%), got ${ce.f0Keep.toFixed(1)}%`);
    // 3. Every resolved real audio clip exists on disk
    const trackConfigs = [
      { preset: "teaching", q: 0, listen: "recon", tonal: false },
      { preset: "teaching", q: 1, listen: "recon", tonal: false },
      { preset: "teaching", q: 1, listen: "recon", tonal: true },
      { preset: "teaching", q: 2, listen: "recon", tonal: false },
      { preset: "teaching", q: 4, listen: "recon", tonal: false },
      { preset: "teaching", q: 8, listen: "recon", tonal: false },
      { preset: "teaching", q: 0, listen: "ref", tonal: true },
      { preset: "teaching", q: 0, listen: "ref", tonal: false },
      { preset: "teaching", q: 1, listen: "err", tonal: false },
      { preset: "mimi", q: 0, listen: "recon", tonal: false },
      { preset: "xcodec2", q: 0, listen: "recon", tonal: false },
      { preset: "voxtral", q: 0, listen: "recon", tonal: false },
      { preset: "mimo", q: 0, listen: "recon", tonal: false },
      { preset: "vibevoice", q: 0, listen: "recon", tonal: false }
    ];
    for (const cfg of trackConfigs) {
      const src = M.resolveAudioTrack(cfg);
      assert.ok(existsSync(fileUrl(src)), `lab01: resolved real audio missing on disk: ${src}`);
    }
    return `Preset SNR(Q=1..8)=${[1, 2, 4, 8].map(q => M.analyzeQuantization(q, false).snrDb.toFixed(1)).join("→")} dB, tonal Q=1 F0=${ce.f0Keep.toFixed(1)}% (${uniqF0.size} levels), real audio clips OK`;
  }

  if (lab.id === "lab02") {
    // 1. Delay pattern exact step count S = T + Q - 1
    assert.deepEqual(Array.from(M.delayGrid(2, 3), row => Array.from(row)),
      [[0, -1, -1], [1, 0, -1], [-1, 1, 0], [-1, -1, 1]]);
    assert.throws(() => M.delayGrid(1, 0), /positive integers/);
    const d30 = M.computeMetrics("delay", 30, false);
    const d600 = M.computeMetrics("delay", 600, false);
    assert.equal(d30.tFrames, 375);
    assert.equal(d30.steps, M.delayScheduleSteps(375, 8));
    assert.equal(d30.steps, 382, "lab02: 30s delay steps must equal 375 + 8 - 1 = 382");
    assert.equal(d30.firstPktMs, 640, "lab02: delay Q=8 first-packet latency must be 640 ms");
    assert.equal(d600.steps, 7507, "lab02: 10min delay steps must equal 7500 + 8 - 1 = 7507");
    // 2. Flatten vs Parallel vs Moshi RQ vs TMRoPE
    assert.equal(M.computeMetrics("flatten", 30, false).steps, 3000);
    assert.equal(M.computeMetrics("parallel", 30, false).steps, 375);
    const rq30 = M.computeMetrics("rq", 30, false);
    assert.equal(rq30.steps, 375);
    assert.equal(rq30.firstPktMs, 160);
    // 3. 40 ms TMRoPE physical tick spacing & mrope_section = [16, 24, 24]
    assert.equal(M.TMROPE_TICK_MS, 40, "lab02: TMRoPE tick spacing must be 40 ms");
    assert.equal(M.tmropeTick(0), 0);
    assert.equal(M.tmropeTick(80), 2, "lab02: 12.5 Hz (80 ms) audio frame must span 2 TMRoPE ticks");
    assert.equal(M.tmropeTick(2000), 50, "lab02: 2 s interleaved chunk must span 50 TMRoPE ticks");
    assert.deepEqual(Array.from(M.MROPE_SECTION), [16, 24, 24]);
    assert.equal(M.computeMetrics("tmrope", 30, false).firstPktMs, null);
    assert.equal(M.computeMetrics("tmrope80", 30, false).firstPktMs, 234);
    // 4. Key Counterexample: 75 Hz x 8 flattened at 10 min
    const ce = M.computeMetrics("flatten", 600, true);
    assert.equal(ce.steps, 360000);
    assert.equal(ce.flopsMult, 2304);
    assert.ok(ce.kvMhaGiB > 170, `lab02: CE MHA KV should exceed 80 GiB H100 (got ${ce.kvMhaGiB.toFixed(1)} GiB)`);
    return `Delay(30s/10m)=${d30.steps}/${d600.steps} steps, TMRoPE=${M.TMROPE_TICK_MS}ms tick, CE(10m)=${ce.steps} steps (${ce.kvMhaGiB.toFixed(1)} GiB MHA)`;
  }

  if (lab.id === "lab03") {
    // 1. OT-CFM straight-line convergence as N increases (1 -> 32)
    const ot1 = M.simulateODE("otcfm", 1, 2.0);
    const ot2 = M.simulateODE("otcfm", 2, 2.0);
    const ot8 = M.simulateODE("otcfm", 8, 2.0);
    const ot32 = M.simulateODE("otcfm", 32, 2.0);
    assert.ok(ot8.l2Err < ot2.l2Err && ot32.l2Err < ot8.l2Err, "lab03: OT-CFM L2 drift must decrease with N");
    assert.ok(ot8.l2Err < 0.15 && ot8.snrDb > 18.0, `lab03: OT-CFM N=8 failed convergence (L2=${ot8.l2Err}, SNR=${ot8.snrDb})`);
    // 2. Counterexample B: 2-step Curved VP-SDE collapse vs 2-step MeanFlow & OT-CFM
    const cur2 = M.simulateODE("curved", 2, 2.0);
    const mf2 = M.simulateODE("meanflow", 2, 2.0);
    assert.ok(cur2.l2Err > 1.0 && cur2.snrDb < 14.0, `lab03: 2-step curved should collapse (L2=${cur2.l2Err}, SNR=${cur2.snrDb})`);
    assert.ok(ot2.l2Err < cur2.l2Err * 0.35, "lab03: OT-CFM 2-step must vastly outperform curved VP-SDE");
    assert.ok(mf2.l2Err < 0.10 && mf2.snrDb > 20.0 && mf2.effNfe === 2, "lab03: 2-step MeanFlow must converge in 2 CFG-distilled passes");
    // 3. Counterexample A: CFG w=8.0 overshoot & metallic clipping
    const cfg8 = M.simulateODE("otcfm", 8, 8.0);
    assert.equal(cfg8.overshoot, 1.0);
    assert.ok(cfg8.l2Err > 2.5 && cfg8.clipPct > 40.0, `lab03: CFG w=8 must trigger overshoot & clipping (L2=${cfg8.l2Err}, clip=${cfg8.clipPct}%)`);
    assert.ok(cfg8.snrDb < ot8.snrDb - 10.0, "lab03: CFG w=8 must severely degrade spectral SNR");
    assert.equal(M.synthesizeAudio, undefined, "lab03: 18-harmonic synthetic speech generator must be removed");
    assert.equal(M.encodeWav16Bytes, undefined, "lab03: synthetic WAV Blob encoder must be removed");
    // 4. Analytic limiter stats & real bundled audio track resolution across modes
    for (const [label, sim, isRef] of [["ref", ot8, true], ["otcfm", ot8, false], ["curved2", cur2, false], ["meanflow", mf2, false], ["cfg8", cfg8, false]]) {
      const lim = M.computeLimiterStats(sim, isRef);
      if (label === "cfg8") {
        assert.equal(sim.clipPct, 42);
        assert.ok(lim.limitedCount > 0 && lim.limitedCount < lim.totalSamples, "lab03: CFG w=8 must report positive analytic limiter exceedances");
      } else {
        assert.equal(lim.limitedCount, 0);
      }
      const track = M.resolveAudioTrack(sim, isRef);
      assert.ok(existsSync(fileUrl(track)), `lab03(${label}): missing bundled real audio clip ${track}`);
    }
    return `OT-CFM(N=8) L2=${ot8.l2Err.toFixed(3)} SNR=${ot8.snrDb.toFixed(1)}dB, Curved(N=2) L2=${cur2.l2Err.toFixed(2)}, CFG(8) estimated clip=${cfg8.clipPct.toFixed(1)}%, real audio clips OK`;
  }

  if (lab.id === "lab04") {
    const cas = M.computePipeline("cascaded");
    const dup = M.computePipeline("duplex");
    assert.equal(cas.totalMs, 1150, "lab04: cascaded total latency must be 1150 ms");
    assert.equal(dup.totalMs, 320, "lab04: native full-duplex latency must be 320 ms");
    assert.ok(Math.abs(dup.speedupVsCascaded - 1150 / 320) < 1e-9, "lab04: speedup ratio mismatch");
    assert.ok(Math.abs(cas.ratioToHuman - 5.75) < 1e-9 && Math.abs(dup.ratioToHuman - 1.60) < 1e-9);
    // Key counterexample: café backchannel false barge-in vs full-duplex DUAL continue
    const bCas = M.simulateBargeIn("cascaded", true);
    const bDup = M.simulateBargeIn("duplex", true);
    const bTrue = M.simulateBargeIn("duplex", false);
    assert.equal(bCas.outcome, "false_barge_in");
    assert.equal(bCas.isError, true);
    assert.equal(bCas.flushedBuffer, true);
    assert.equal(bCas.truncatedMs, 620);
    assert.equal(bDup.outcome, "backchannel_continue");
    assert.equal(bDup.nextFsm, "DUAL");
    assert.equal(bDup.isError, false);
    assert.equal(bDup.flushedBuffer, false);
    assert.equal(bTrue.outcome, "true_barge_in");
    assert.ok(M.BEEP_GAIN > 0 && M.BEEP_GAIN <= 0.1, "lab04: WebAudio cue gain should be gentle & fixed");
    return `Cascaded=${cas.totalMs}ms vs Duplex=${dup.totalMs}ms (${dup.speedupVsCascaded.toFixed(2)}x), Cafe CE: false_barge_in vs DUAL`;
  }

  if (lab.id === "lab05") {
    // 1. GRPO zero-variance collapse law
    const gBal = M.computeGrpoGroup(8, 0.5, 0.24, false);
    const gCol = M.computeGrpoGroup(8, 1.0, 0.0, true);
    assert.ok(Math.abs(gBal.pCollapse - 1 / 128) < 1e-12, "lab05: pCollapse(p=0.5,G=8) must be 1/128");
    for (const [G, tie] of [[2, 1 / 2], [4, 1 / 8], [8, 1 / 128], [16, 1 / 32768]]) {
      for (const spread of [0, 0.24, 0.5]) {
        const group = M.computeGrpoGroup(G, 0.5, spread, false);
        assert.equal(group.pCollapse, tie);
        assert.equal(group.uEff, 1 - tie);
        assert.equal(group.isCollapsed, spread === 0);
        assert.equal(group.advNorm === 0, spread === 0);
      }
    }
    assert.equal(gBal.isCollapsed, false);
    assert.ok(gBal.advNorm > 0.99);
    assert.equal(gCol.isCollapsed, true);
    assert.equal(gCol.sigma, 0);
    assert.equal(gCol.advNorm, 0);
    assert.ok(gCol.advantages.every(a => a === 0), "lab05: CE-A must yield identically zero advantages");
    // 2. FIXED GSPO independent-flip MoE variance suppression (Ch 13 E13-03 / fig85 / fig151 — ZERO paired cancellation!)
    const gspo = M.computeGspoStats("gspo", 8);
    const gspoShort = M.computeGspoStats("gspo", 8, { seqLen: 32 });
    const gspoLong = M.computeGspoStats("gspo", 8, { seqLen: 256 });
    const gspo512 = M.computeGspoStats("gspo", 8, { seqLen: 512 });
    // The largest ratio can differ from the one farthest from 1, including at L=128.
    for (const sample of [gspoShort, gspo, gspoLong, gspo512]) {
      assert.equal(sample.maxSeqRatio, Math.max(...sample.allSeqRatios));
      assert.equal(sample.maxTokRatio, Math.max(...sample.allTokenRatios));
      const outside = sample.allSeqRatios.filter(r => r < 0.9996 || r > 1.0004);
      assert.equal(sample.seqTightOutsidePct, outside.length / sample.allSeqRatios.length * 100);
    }
    assert.equal(gspo512.allTokenRatios.length, 48 * 512);
    assert.equal(gspo512.cltTheoryStd, gspo.cltTheoryStd / 2);
    assert.ok(Math.abs(gspo512.cltTheoryStd ** 2 - (0.1 * 1.15 ** 2 + 0.00025 ** 2) / 512) < 1e-15);
    assert.equal(gspo.pairedCancellation, false, "lab05: GSPO must use independent MoE flips without paired cancellation");
    assert.ok(gspo.stdSuppression > 15.0 && gspo.stdSuppression < 80.0,
      `lab05: simulated ratio SD comparison at L=128 expected in (15x, 80x), got ${gspo.stdSuppression.toFixed(1)}x`);
    assert.ok(gspo.varSuppression > 300.0, `lab05: GSPO variance suppression expected >300x, got ${gspo.varSuppression.toFixed(1)}x`);
    assert.ok(gspoLong.stdSeq < gspoShort.stdSeq, "lab05: seeded sequence ratio SD should be smaller in this longer run");
    assert.ok(gspo.seqOutOfBandPct < 5.0, `lab05: GSPO sequence ratios should stay inside [0.8,1.2] (got ${gspo.seqOutOfBandPct}% out)`);
    assert.ok(gspo.tokOutOfBandPct > 5.0 && gspo.maxTokRatio > 5.0, "lab05: expected large token ratios in this simulation");
    // 3. FIXED DiffRO nonlinear MTR Pure-Soft vs Straight-Through (ST) bias-variance tradeoff (Ch 13 E13-04 / fig57)
    const dCold = M.computeDiffRO(0.10);
    const dMin = M.computeDiffRO(0.05);
    assert.equal(dMin.Tg, 0.05);
    assert.ok([dMin.stVar, dMin.softVar, dMin.stBiasL2].every(Number.isFinite));
    assert.notEqual(dMin.stVar, dCold.stVar);
    const dHalf = M.computeDiffRO(0.50);
    const dSweet = M.computeDiffRO(1.00);
    const dHot = M.computeDiffRO(3.00);
    for (const [lbl, d] of [["0.1", dCold], ["0.5", dHalf], ["1.0", dSweet], ["3.0", dHot]]) {
      assert.ok(d.stVar > d.softVar, `lab05: DiffRO T_g=${lbl} must distinguish stVar (${d.stVar.toFixed(4)}) > softVar (${d.softVar.toFixed(4)})`);
    }
    assert.ok(dCold.stVarRatioToReinforce > 8.0 && dCold.softVarRatioToReinforce > 4.0,
      `lab05: cold DiffRO T_g=0.1 must explode both ST (${dCold.stVarRatioToReinforce.toFixed(1)}x) and Soft (${dCold.softVarRatioToReinforce.toFixed(1)}x)`);
    assert.ok(dSweet.softVarRedVsRf > 3.5 && dSweet.stVarRedVsRf > 1.1 && dSweet.stVarRedVsRf < dSweet.softVarRedVsRf * 0.55,
      `lab05: T_g=1.0 must separate Pure-Soft (${dSweet.softVarRedVsRf.toFixed(2)}x) vs ST (${dSweet.stVarRedVsRf.toFixed(2)}x) matching E13-04/fig57`);
    assert.ok(dSweet.cosSim > 0.95, `lab05: sweet-spot DiffRO T_g=1.0 must preserve cosine alignment (got ${dSweet.cosSim.toFixed(3)})`);
    assert.ok(dHot.stBiasL2 > dHalf.stBiasL2 && dHot.stBiasL2 > dSweet.stBiasL2,
      "lab05: hot T_g=3.0 must have strictly higher ST L2 bias than T_g=0.5 and T_g=1.0");
    // 4. DuplexPO surgical window mask
    const dupMask = M.computeDuplexPO(1.0, true);
    const dupGlob = M.computeDuplexPO(1.0, false);
    assert.equal(dupMask.gradLeak, 0);
    assert.equal(dupGlob.gradLeak, 1 / 10);
    assert.equal(M.computeDuplexPO(2, false).gradLeak, 2 / 10);
    assert.equal(M.computeDuplexPO(0, false).gradLeak, 0);
    assert.equal(dupMask.semanticScore.toFixed(2), "78.12");
    assert.equal(dupMask.yieldRate, dupGlob.yieldRate);
    // 5. WER-vs-Prosody Goodhart reward hacking + audible F0 collapse & WAV
    const hack = M.simulateWerProsody(0.0, 0.001);
    const guard = M.simulateWerProsody(0.8, 0.025);
    assert.equal(M.simulateWerProsody(0.8).finalWer.toFixed(2), "4.36");
    assert.equal(M.simulateWerProsody(0).finalWer.toFixed(2), "2.87");
    assert.ok(hack.finalWer < guard.finalWer, "lab05: pure WER hacking should push proxy WER lower");
    assert.ok(hack.mosDrop > 0.6 && hack.finalMos < guard.finalMos - 0.5 && hack.finalUd > 1.2, "lab05: expected a drop in the simulated naturalness score");
    assert.equal(M.synthesizeProsodyAudio, undefined, "lab05: synthetic prosody speech generator must be removed");
    assert.equal(M.encodeWav16MonoBytes, undefined, "lab05: synthetic WAV Blob encoder must be removed");
    const trNat = M.computeF0Trace(guard, true);
    const trHack = M.computeF0Trace(hack, false);
    const f0Std = trace => {
      const m = trace.reduce((a, b) => a + b.f0, 0) / trace.length;
      return Math.sqrt(trace.reduce((a, b) => a + (b.f0 - m) ** 2, 0) / trace.length);
    };
    assert.ok(f0Std(trNat) > 18.0 && f0Std(trHack) < 2.0, "lab05: WER hacking must flatten analytic F0 contour into monotone");
    for (const cfg of [
      { audioMode: "ref", wPro: 0.8, ceB: false, lang: "zh" },
      { audioMode: "ref", wPro: 0.8, ceB: false, lang: "en" },
      { audioMode: "policy", wPro: 0.8, ceB: false, lang: "zh" },
      { audioMode: "policy", wPro: 0.4, ceB: false, lang: "zh" },
      { audioMode: "policy", wPro: 0.0, ceB: true, lang: "zh" },
      { audioMode: "policy", wPro: 0.0, ceB: true, lang: "en" }
    ]) {
      const src = M.resolveAudioTrack(cfg);
      assert.ok(existsSync(fileUrl(src)), `lab05: resolved real audio clip missing: ${src}`);
    }
    return `GRPO CE-A Â=0, GSPO=${gspo.stdSuppression.toFixed(1)}x std (${Math.round(gspo.varSuppression)}x var, i.i.d.), DiffRO(1.0) Soft=${dSweet.softVarRedVsRf.toFixed(2)}x/ST=${dSweet.stVarRedVsRf.toFixed(2)}x, WER-hack ΔS=-${hack.mosDrop.toFixed(2)}, real audio clips OK`;
  }

  if (lab.id === "lab06") {
    // 1. Uniform quant SQNR vs outlier kurtosis (Ch 14 §14.3.1, E14-07)
    const sqClean = M.computeUniformQuantSqnr(4, 1.0);
    const sqOutlier = M.computeUniformQuantSqnr(4, 12.0);
    assert.ok(sqOutlier.excessKurtosis > 15.0 && Math.abs(sqClean.excessKurtosis) < 1.0,
      `lab06: 12x outlier must spike excess kurtosis (${sqClean.excessKurtosis.toFixed(2)} -> ${sqOutlier.excessKurtosis.toFixed(2)})`);
    assert.ok(sqOutlier.sqnrPerTensorDb < 9.0 && sqOutlier.sqnrPerTensorDb < sqClean.sqnrPerTensorDb - 7.0,
      `lab06: high kurtosis must collapse per-tensor INT4 SQNR (${sqClean.sqnrPerTensorDb.toFixed(2)} -> ${sqOutlier.sqnrPerTensorDb.toFixed(2)} dB)`);
    assert.ok(sqOutlier.perChannelGainDb > 9.0,
      `lab06: per-channel scaling must rescue >9 dB SQNR (got +${sqOutlier.perChannelGainDb.toFixed(2)} dB)`);
    // 1b. Interactive heavy-tail activation kurtosis sweep (Appendix C fig87b)
    const ht1 = M.computeHeavyTailSqnr(1.0);
    const ht7 = M.computeHeavyTailSqnr(7.0);
    const ht12 = M.computeHeavyTailSqnr(12.0);
    assert.ok(ht1.kurtosisHeavy < 3.5 && ht7.kurtosisHeavy > 15.0 && ht12.kurtosisHeavy > ht7.kurtosisHeavy,
      `lab06: heavy-tail kurtosis must climb monotonically (${ht1.kurtosisHeavy.toFixed(1)} -> ${ht7.kurtosisHeavy.toFixed(1)} -> ${ht12.kurtosisHeavy.toFixed(1)})`);
    assert.ok(ht1.sqnr4HeavyDb > ht7.sqnr4HeavyDb + 8.0 && ht7.sqnr4HeavyDb > ht12.sqnr4HeavyDb,
      `lab06: 4-bit SQNR must collapse monotonically with kurtosis (${ht1.sqnr4HeavyDb.toFixed(1)} -> ${ht7.sqnr4HeavyDb.toFixed(1)} -> ${ht12.sqnr4HeavyDb.toFixed(1)} dB)`);
    // 2. Three-subsystem heterogeneous quantization & H100 VRAM/PESQ/SER (+0 stream vocoder INT4 trap)
    const fp16 = M.computeQuantSystem("7b", "fp16", "fp16", "fp16");
    const rec = M.computeQuantSystem("7b", "int8", "int8", "tmimi");
    const ceA = M.computeQuantSystem("7b", "int8", "int8", "int4");
    const llm4 = M.computeQuantSystem("7b", "int4", "int8", "tmimi");
    assert.equal(rec.totalVram1StreamGib.toFixed(2), "10.31");
    assert.equal(rec.h100Streams, 140);
    assert.equal(ceA.h100Streams, 140);
    assert.ok(rec.h100Streams > fp16.h100Streams, "lab06: hetero int8+tmimi must increase H100 streams over FP16");
    assert.ok(ceA.h100Streams - rec.h100Streams <= 1, `lab06: vocoder INT4 should yield ~0 stream gain over T-Mimi (${rec.h100Streams} -> ${ceA.h100Streams})`);
    assert.ok(rec.vocWeightSharePct < 6.0, `lab06: vocoder weight share should be <6%, got ${rec.vocWeightSharePct.toFixed(2)}%`);
    // Table 2 contains no FP16 row. The 3.16 score comes from a later training stage.
    assert.equal(fp16.vocMetrics, null);
    for (const [mode, pesq, sisdr] of [["tmimi", 2.99, 19.62], ["int8", 2.74, 18.42], ["int4", 2.32, 15.82]]) {
      const row = M.computeQuantSystem("7b", "int8", "int8", mode).vocMetrics;
      assert.equal(row.pesq, pesq);
      assert.equal(row.sisdr, sisdr);
    }
    assert.equal(llm4.llmMetrics.emotion - fp16.llmMetrics.emotion, -34);
    assert.equal(llm4.llmMetrics.lexical, fp16.llmMetrics.lexical);
    assert.equal(rec.encMetrics.fricErrDb, null);
    assert.equal(M.computeQuantSystem("7b", "int8", "int4", "tmimi").encMetrics.fricErrDb, -2.06);
    // 3. Real local vocoder comparison audio resolution (zero JS synthesized voice/buzz)
    assert.equal(M.synthesizeVocoderAudio, undefined, "lab06: synthetic vocoder speech generator must be removed");
    assert.equal(M.synthesizeBinauralFOA, undefined, "lab06: synthetic FOA speech generator must be removed");
    assert.equal(M.encodeWav16Bytes, undefined, "lab06: synthetic WAV Blob encoder must be removed");
    for (const vp of ["fp16", "tmimi", "int8", "int4"]) {
      const src = M.resolveVocoderAudioTrack(vp);
      assert.ok(existsSync(fileUrl(src)), `lab06: vocoder(${vp}) real audio missing: ${src}`);
    }
    // 4. FOA active intensity DOA & stereo-to-mono collapse (Ch 37)
    const foa45 = M.computeFOA(45, 0, false);
    const foaNeg45 = M.computeFOA(-45, 0, false);
    const foa0 = M.computeFOA(0, 0, false);
    const mono45 = M.computeFOA(45, 0, true);
    assert.ok(Math.abs(foa45.estAzDeg - 45.0) < 1e-9, "lab06: FOA +45° DOA estimate mismatch");
    assert.ok(Math.abs(foa45.normIntensityRatio - 1.0) < 1e-9 && foa45.diffuseness < 1e-9);
    assert.ok(foa45.itdMs > 0.3 && foa45.ildDb > 4.0);
    assert.equal(mono45.Y, 0);
    assert.equal(mono45.Z, 0);
    assert.equal(mono45.X, 0);
    assert.equal(mono45.iNorm, 0);
    assert.equal(mono45.normIntensityRatio, 0);
    assert.equal(mono45.diffuseness, 1);
    assert.equal(mono45.estAzDeg, null);
    assert.equal(mono45.fisherInfoZero, true);
    assert.equal(mono45.itdMs, 0);
    assert.equal(mono45.ildDb, 0);

    const binFoa = M.estimateBinauralRms(foa45);
    const binMono = M.estimateBinauralRms(mono45);
    assert.ok(binFoa.rmsLDbfs > binFoa.rmsRDbfs + 3.0, "lab06: +45° FOA Left ear must be >3 dB louder than Right");
    assert.ok(Math.abs(binMono.rmsLDbfs - binMono.rmsRDbfs) < 1e-12, "lab06: mono collapse L/R RMS must be identical");
    for (const f of [foa45, foaNeg45, foa0, mono45]) {
      const src = M.resolveFoaAudioTrack(f);
      assert.ok(existsSync(fileUrl(src)), `lab06: FOA real audio clip missing: ${src}`);
    }
    return `HeavyTail(κ=${ht7.kurtosisHeavy.toFixed(1)}): -${ht7.drop4Db.toFixed(1)} dB 4b SQNR, Voc INT4 +${ceA.h100Streams - rec.h100Streams} streams & 50k PESQ 2.99→2.32, FOA +45°→Mono L===R, real audio clips OK`;
  }

  throw new Error(`Unknown lab ${lab.id}`);
}

function checkSimStaticPolicy(sim, html) {
  // 1. Zero external CDN <script>, <link>, or @import URLs
  const extScriptRe = /<script[^>]*\bsrc\s*=\s*["']?(?:https?:|\/\/)/i;
  const extLinkRe = /<link[^>]*\bhref\s*=\s*["']?(?:https?:|\/\/)/i;
  const cssImportRe = /@import\s+(?:url\()?["']?(?:https?:|\/\/)/i;
  assert.ok(!extScriptRe.test(html), `${sim.id}: external <script src> CDN link forbidden`);
  assert.ok(!extLinkRe.test(html), `${sim.id}: external <link href> CDN link forbidden`);
  assert.ok(!cssImportRe.test(html), `${sim.id}: external CSS @import forbidden`);

  const isAllowedOfflineAudioSrc = rawSrc => (
    /^(?:\.\.\/|\.\/)?(?:\.\.\/)*audio\/v2\/[^?#]+\.wav(?:[?#]|$)/i.test(rawSrc) ||
    /^(?:\.\.\/|\.\/)?(?:\.\.\/)*audio\/real_voice\/[^?#]+\.wav(?:[?#]|$)/i.test(rawSrc) ||
    /^(?:\.\.\/|\.\/)?(?:\.\.\/)*audio\/real_bench\/[^?#]+\.(?:ogg|opus|wav)(?:[?#]|$)/i.test(rawSrc) ||
    /^(?:\.\.\/|\.\/)?(?:\.\.\/)*audio\/v4_real\/[^?#]+\.(?:wav|ogg|opus|flac|mp3)(?:[?#]|$)/i.test(rawSrc) ||
    /\.(?:wav|ogg|opus)(?:[?#]|$)/i.test(rawSrc)
  );

  // 2. Zero autoplay on <audio>/<video> & verify static Audio Pack v2 WAV and real_bench/*.ogg paths exist on disk
  const mediaTags = html.match(/<(?:audio|video)\b[^>]*>/gi) || [];
  let v2WavCount = 0;
  let realBenchOggCount = 0;
  for (const tag of mediaTags) {
    assert.ok(!/\bautoplay\b/i.test(tag), `${sim.id}: forbidden autoplay attribute in ${tag}`);
    const attrs = parseAttributes(tag.replace(/^<(?:audio|video)\b/i, "").replace(/\/?>$/, ""));
    if (attrs.src) {
      assert.ok(!/^(?:https?:|\/\/)/i.test(attrs.src), `${sim.id}: external audio src forbidden: ${attrs.src}`);
      assert.ok(isAllowedOfflineAudioSrc(attrs.src), `${sim.id}: unsupported offline audio src format: ${attrs.src}`);
      assert.equal(attrs.preload, "none", `${sim.id}: static <audio src="${attrs.src}"> must set preload="none"`);
      assert.ok("controls" in attrs, `${sim.id}: static <audio src="${attrs.src}"> must include controls`);
      const cleanPath = attrs.src.split(/[?#]/)[0];
      assert.ok(existsSync(fileUrl(cleanPath)), `${sim.id}: missing static audio file ${attrs.src}`);
      if (cleanPath.startsWith("../../audio/v2/")) v2WavCount++;
      if (cleanPath.startsWith("../../audio/real_bench/") && /\.ogg$/i.test(cleanPath)) realBenchOggCount++;
    }
  }
  const sourceTags = html.match(/<source\b[^>]*>/gi) || [];
  for (const tag of sourceTags) {
    const attrs = parseAttributes(tag.replace(/^<source\b/i, "").replace(/\/?>$/, ""));
    if (attrs.src) {
      assert.ok(!/^(?:https?:|\/\/)/i.test(attrs.src), `${sim.id}: external <source src> forbidden: ${attrs.src}`);
      assert.ok(isAllowedOfflineAudioSrc(attrs.src), `${sim.id}: unsupported offline <source src> format: ${attrs.src}`);
      const cleanPath = attrs.src.split(/[?#]/)[0];
      assert.ok(existsSync(fileUrl(cleanPath)), `${sim.id}: missing static audio source ${attrs.src}`);
      if (cleanPath.startsWith("../../audio/v2/")) v2WavCount++;
      if (cleanPath.startsWith("../../audio/real_bench/") && /\.ogg$/i.test(cleanPath)) realBenchOggCount++;
    }
  }
  if (sim.hasV2Audio) {
    assert.ok(v2WavCount >= 3, `${sim.id}: expected >=3 Audio Pack v2 WAV references, found ${v2WavCount}`);
  }
  if (sim.hasRealBenchAudio) {
    assert.ok(realBenchOggCount >= 1, `${sim.id}: expected >=1 assets/audio/real_bench/*.ogg reference, found ${realBenchOggCount}`);
  }
  if (sim.hasAudio) {
    assert.ok(/class="[^"]*\bvol-warn\b[^"]*"/.test(html), `${sim.id}: missing visible .vol-warn volume-safety notice`);
  }
  assert.ok(!/class="[^"]*\bguide-card\b[^"]*\bhide-in-embed\b[^"]*"/i.test(html), `${sim.id}: .guide-card must NOT have .hide-in-embed`);

  // 3. Offline local assets: lab_core.css & lab_core.js must be referenced & exist locally
  assert.ok(/<link[^>]*\bhref\s*=\s*["'](?:\.\/)?lab_core\.css["'][^>]*>/i.test(html), `${sim.id}: missing local <link href="lab_core.css">`);
  assert.ok(/<script[^>]*\bsrc\s*=\s*["'](?:\.\/)?lab_core\.js["'][^>]*>/i.test(html), `${sim.id}: missing local <script src="lab_core.js">`);
  assert.ok(existsSync(fileUrl("lab_core.css")), "Missing assets/readme/lab/lab_core.css");
  assert.ok(existsSync(fileUrl("lab_core.js")), "Missing assets/readme/lab/lab_core.js");

  // 4. Consistent top navigation & back-link pill
  assert.ok(/<nav[^>]*id="topNav"[^>]*>/i.test(html), `${sim.id}: missing <nav id="topNav">`);
  assert.ok(/<a[^>]*class="[^"]*\bback-pill\b[^"]*"[^>]*data-site-page="index\.html"[^>]*>/i.test(html), `${sim.id}: missing back-link pill pointing to index.html`);

  // 5. Syntax-check all inline <script> blocks
  const scripts = extractInlineScripts(html);
  const inlineScripts = scripts.filter(s => !s.attrs.src && s.code.trim().length > 0);
  assert.ok(inlineScripts.length >= 1, `${sim.id}: expected at least 1 inline <script> block`);
  for (let i = 0; i < inlineScripts.length; i++) {
    new vm.Script(inlineScripts[i].code, { filename: `${sim.file}#script${i}` });
  }
  return { inlineScripts };
}

function collectSimEnglishCjkViolations(dom, sim, stageLabel) {
  const issues = [];
  if (CJK_RE.test(dom.documentObj.title)) {
    issues.push(`[${stageLabel}] document.title has CJK: "${dom.documentObj.title}"`);
  }
  if (dom.documentObj.documentElement.lang !== "en") {
    issues.push(`[${stageLabel}] <html lang> expected "en", got "${dom.documentObj.documentElement.lang}"`);
  }

  const sim12SampleIds = new Set([
    "refInput", "hypInput", "refNormPreview", "hypNormPreview",
    "diffFlow", "rawDiffFlow", "dpMatrixWrap", "diagBox",
  ]);

  const isInsideSim12Sample = el => {
    if (!sim.allowCodeSwitchSample) return false;
    let cur = el;
    while (cur && cur.tag !== "document") {
      if (sim12SampleIds.has(cur.id)) return true;
      if ((cur.className || "").split(/\s+/).includes("switch-ex")) return true;
      cur = cur.parent;
    }
    return false;
  };

  for (const el of dom.getLiveElements()) {
    if (el.tag === "script" || el.tag === "style" || el.tag === "noscript" || el.tag === "title" || el.tag === "head" || el.tag === "html" || el.tag === "body" || el.tag === "main") {
      continue;
    }
    if (el.id === "langBtn" || el.id === "embedLangBtn") {
      continue;
    }
    for (const attrName of ["aria-label", "title", "placeholder"]) {
      const val = el.getAttribute(attrName);
      if (val && CJK_RE.test(val)) {
        issues.push(`[${stageLabel}] <${el.tag} id="${el.id}"> ${attrName} has CJK: "${val}"`);
      }
    }
    if (el.tag === "optgroup") {
      const lbl = el.getAttribute("label") || "";
      if (CJK_RE.test(lbl)) {
        issues.push(`[${stageLabel}] <optgroup id="${el.id}"> label has CJK: "${lbl}"`);
      }
    }
    if (isInsideSim12Sample(el)) continue;
    const ownText = el._innerHTML !== null ? stripTags(el._innerHTML) : el._textParts.join("").trim();
    if (ownText && CJK_RE.test(ownText)) {
      issues.push(`[${stageLabel}] <${el.tag} id="${el.id}" data-i18n="${el.dataset.i18n || ""}"> text has CJK: "${ownText.slice(0, 80)}"`);
    }
  }

  for (const entry of dom.canvasLogs) {
    if (CJK_RE.test(entry.text)) {
      issues.push(`[${stageLabel}] canvas#${entry.canvasId} ${entry.op} has CJK: "${entry.text}"`);
    }
  }
  return issues;
}

function verifySimEnglishZeroCjk(sim, html, inlineScripts) {
  const dom = buildMockDom(html, { lang: "en", fileName: sim.file });
  const ctx = vm.createContext(dom.sandbox);
  // Load shared lab_core.js first, then inline scripts
  vm.runInContext(LAB_CORE_JS, ctx, { filename: "lab_core.js" });
  for (let i = 0; i < inlineScripts.length; i++) {
    vm.runInContext(inlineScripts[i].code, ctx, { filename: `${sim.file}#script${i}` });
  }

  assert.equal(dom.audioPlayCalls.length, 0, `${sim.id}: audio.play() called during init`);
  assert.equal(dom.webAudioStartCalls.length, 0, `${sim.id}: AudioContext oscillator started during init`);

  // Verify shared 17-tool switcher & overview link auto-mounted into .top-nav
  const switcher = dom.byId.get("labToolSwitcher");
  assert.ok(switcher, `${sim.id}: #labToolSwitcher not auto-mounted`);
  const switcherOpts = switcher.querySelectorAll("option[data-tool-id]");
  const expectedSwitcherLen = typeof ctx.LabCore?.getActiveTools === "function"
    ? ctx.LabCore.getActiveTools().length
    : EXPECTED_TOOL_COUNT;
  assert.equal(switcherOpts.length, expectedSwitcherLen, `${sim.id}: expected ${expectedSwitcherLen} options in #labToolSwitcher, got ${switcherOpts.length}`);
  const overviewLink = dom.byId.get("labOverviewLink");
  assert.ok(overviewLink, `${sim.id}: #labOverviewLink not auto-mounted`);
  assert.equal(overviewLink.getAttribute("href"), "../../../site_en/labs.html", `${sim.id}: EN overview href mismatch`);

  // Verify all site links switched to ../../../site_en/
  const siteLinks = dom.documentObj.querySelectorAll("a[data-site-page]");
  assert.ok(siteLinks.length >= sim.sitePages.length, `${sim.id}: expected >= ${sim.sitePages.length} [data-site-page] links`);
  for (const a of siteLinks) {
    assert.ok(a.getAttribute("href").startsWith("../../../site_en/"), `${sim.id}: link ${a.dataset.sitePage} did not switch to site_en (${a.getAttribute("href")})`);
  }

  const initIssues = collectSimEnglishCjkViolations(dom, sim, "init");
  assert.equal(initIssues.length, 0, `${sim.id}: stray CJK detected in ?lang=en mode:\n  - ${initIssues.join("\n  - ")}`);

  if (sim.id === "sim01") {
    const aliasBtn = dom.byId.get("btnPlayAliasAudio");
    assert.ok(aliasBtn, "sim01: missing #btnPlayAliasAudio");
    aliasBtn.click();
    assert.ok(dom.webAudioStartCalls.length >= 1, "sim01: clicking #btnPlayAliasAudio must trigger WebAudio oscillator");
    assert.equal(collectSimEnglishCjkViolations(dom, sim, "aliasAudio:on").length, 0, "sim01: CJK leak in aliasAudio status");
    aliasBtn.click();
    assert.equal(collectSimEnglishCjkViolations(dom, sim, "aliasAudio:off").length, 0, "sim01: CJK leak after stopping aliasAudio");
    // Merged Sim-02 (Mel Filterbank & Conv RF) tab checks
    dom.canvasLogs.length = 0;
    dom.byId.get("tabBtnMelRf")?.click();
    assert.equal(dom.byId.get("tabBtnMelRf").getAttribute("aria-selected"), "true", "sim01: tabBtnMelRf failed to activate");
    assert.equal(dom.byId.get("modMelRf").hidden, false, "sim01: modMelRf failed to show");
    assert.equal(collectSimEnglishCjkViolations(dom, sim, "mel_rf:mel").length, 0, "sim01: CJK leak in mel_rf mel panel");
    dom.canvasLogs.length = 0;
    dom.byId.get("tab-rf")?.click();
    assert.equal(dom.byId.get("tab-rf").getAttribute("aria-selected"), "true", "sim01: tab-rf failed to activate");
    assert.equal(dom.byId.get("panel-rf").hidden, false, "sim01: panel-rf failed to show");
    assert.equal(collectSimEnglishCjkViolations(dom, sim, "mel_rf:rf").length, 0, "sim01: CJK leak in mel_rf rf panel");
    dom.byId.get("tabBtnAll")?.click();
  }

  // Roundtrip EN -> ZH -> EN via #langBtn
  const langBtn = dom.byId.get("langBtn");
  assert.ok(langBtn, `${sim.id}: missing #langBtn`);
  langBtn.click();
  assert.equal(dom.documentObj.documentElement.lang, "zh-CN", `${sim.id}: toggle EN->ZH failed`);
  dom.canvasLogs.length = 0;
  langBtn.click();
  const rtIssues = collectSimEnglishCjkViolations(dom, sim, "roundtrip:ZH->EN");
  assert.equal(rtIssues.length, 0, `${sim.id}: stray CJK after ZH->EN roundtrip:\n  - ${rtIssues.join("\n  - ")}`);

  // Verify ?embed=1 (and ?tab=... when applicable) hides the 17-tool switcher and activates <html class="lab-embed">
  const embedQuery = sim.focusTabCheck ? `embed=1&tab=${sim.focusTabCheck.query}` : "embed=1";
  const embedDom = buildMockDom(html, { lang: "en", fileName: sim.file, extraQuery: embedQuery });
  const embedCtx = vm.createContext(embedDom.sandbox);
  vm.runInContext(LAB_CORE_JS, embedCtx, { filename: "lab_core.js" });
  for (let i = 0; i < inlineScripts.length; i++) {
    vm.runInContext(inlineScripts[i].code, embedCtx, { filename: `${sim.file}#embed-script${i}` });
  }
  assert.equal(embedDom.byId.get("labToolSwitcher"), undefined, `${sim.id}: #labToolSwitcher must not mount in ?embed=1 mode`);
  assert.ok(embedDom.documentObj.documentElement.classList.contains("lab-embed"), `${sim.id}: <html class="lab-embed"> must be active in ?embed=1 mode`);
  if (sim.focusTabCheck) {
    const fTab = embedDom.byId.get(sim.focusTabCheck.tabId);
    const fPanel = embedDom.byId.get(sim.focusTabCheck.panelId);
    assert.ok(fTab && fPanel, `${sim.id}: missing focus target ${sim.focusTabCheck.tabId}/${sim.focusTabCheck.panelId}`);
    assert.equal(fTab.getAttribute("aria-selected"), "true", `${sim.id}: ?tab=${sim.focusTabCheck.query} did not activate ${sim.focusTabCheck.tabId}`);
    assert.equal(fPanel.hidden, false, `${sim.id}: ?tab=${sim.focusTabCheck.query} did not reveal ${sim.focusTabCheck.panelId}`);
  }

  // Verify ?lang=en-US normalizes cleanly to English with 0 CJK leaks
  const enUsDom = buildMockDom(html, { lang: "en-US", fileName: sim.file });
  const enUsCtx = vm.createContext(enUsDom.sandbox);
  vm.runInContext(LAB_CORE_JS, enUsCtx, { filename: "lab_core.js" });
  for (let i = 0; i < inlineScripts.length; i++) {
    vm.runInContext(inlineScripts[i].code, enUsCtx, { filename: `${sim.file}#en-us-script${i}` });
  }
  const enUsIssues = collectSimEnglishCjkViolations(enUsDom, sim, "init:en-US");
  assert.equal(enUsIssues.length, 0, `${sim.id}: stray CJK detected in ?lang=en-US mode:\n  - ${enUsIssues.join("\n  - ")}`);
}

function verifyRetiredRedirectShell(shell) {
  assert.ok(existsSync(fileUrl(shell.file)), `${shell.id}: missing retired redirect shell ${shell.file}`);
  const html = readFileSync(fileUrl(shell.file), "utf8");
  const byteLen = Buffer.byteLength(html, "utf8");
  assert.ok(byteLen < 1500, `${shell.id}: redirect shell must be < 1,500 B (got ${byteLen} B)`);
  assert.ok(/<meta[^>]*http-equiv\s*=\s*["']?refresh["']?/i.test(html), `${shell.id}: missing <meta http-equiv="refresh"> fallback`);
  const extScriptRe = /<script[^>]*\bsrc\s*=\s*["']?(?:https?:|\/\/)/i;
  const extLinkRe = /<link[^>]*\bhref\s*=\s*["']?(?:https?:|\/\/)/i;
  assert.ok(!extScriptRe.test(html), `${shell.id}: external <script src> forbidden in redirect shell`);
  assert.ok(!extLinkRe.test(html), `${shell.id}: external <link href> forbidden in redirect shell`);
  assert.ok(!/\bautoplay\b/i.test(html), `${shell.id}: autoplay forbidden in redirect shell`);
  const targetFile = basename(shell.defaultTargetPath || shell.defaultTarget.split("?")[0]);
  assert.ok(targetFile && existsSync(fileUrl(targetFile)), `${shell.id}: redirect target file missing: ${targetFile}`);
  assert.ok(
    html.includes(shell.defaultTarget) || html.includes(targetFile),
    `${shell.id}: redirect shell does not reference manifest target ${shell.defaultTarget}`
  );
  const inlineScripts = extractInlineScripts(html).filter(s => !s.attrs.src && s.code.trim());
  assert.ok(inlineScripts.length >= 1, `${shell.id}: missing inline JS redirect script`);
  const runRedirect = qs => {
    let replaced = null;
    const sb = {
      location: { search: qs, hash: "#sec1", replace(u) { replaced = String(u); } },
      URLSearchParams,
    };
    const ctx = vm.createContext(sb);
    for (const script of inlineScripts) {
      vm.runInContext(script.code, ctx, { filename: `${shell.file}#redirect` });
    }
    return replaced;
  };
  // Test default route + preserve_params (lang/embed/theme)
  const defOut = runRedirect("?lang=en&embed=1&theme=dark");
  assert.ok(defOut && defOut.startsWith(targetFile + "?"), `${shell.id}: default redirect target mismatch (${defOut})`);
  const defParams = new URLSearchParams(defOut.split("#")[0].split("?")[1] || "");
  if (shell.defaultTab) assert.equal(defParams.get("tab"), shell.defaultTab, `${shell.id}: default tab mismatch`);
  for (const k of shell.preserveParams) {
    assert.ok(defParams.get(k), `${shell.id}: default redirect lost param ${k} (${defOut})`);
  }
  // Test every declared tab_route
  for (const [tabKey, routeTarget] of Object.entries(shell.tabRoutes)) {
    const [rFile, rQs = ""] = String(routeTarget).split("?");
    const rExpectedTab = new URLSearchParams(rQs).get("tab") || tabKey;
    const out = runRedirect(`?tab=${encodeURIComponent(tabKey)}&lang=en&embed=1&theme=dark`);
    assert.ok(out && out.startsWith(basename(rFile) + "?"), `${shell.id}: tab=${tabKey} redirect mismatch (${out})`);
    const outParams = new URLSearchParams(out.split("#")[0].split("?")[1] || "");
    assert.equal(outParams.get("tab"), rExpectedTab, `${shell.id}: tab=${tabKey} landed tab mismatch (${out})`);
    assert.equal(outParams.get("lang"), "en", `${shell.id}: tab=${tabKey} lost lang=en`);
    assert.equal(outParams.get("embed"), "1", `${shell.id}: tab=${tabKey} lost embed=1`);
    assert.equal(outParams.get("theme"), "dark", `${shell.id}: tab=${tabKey} lost theme=dark`);
  }
}

function verifyLabCoreAudioMutexContract() {
  const postedToParent = [];
  const winListeners = Object.create(null);
  const docListeners = Object.create(null);
  let audioPausedCount = 0;
  let webAudioStoppedCount = 0;
  const fakeAudioA = { tagName: "AUDIO", paused: false, pause() { this.paused = true; audioPausedCount++; } };
  const fakeAudioB = { tagName: "AUDIO", paused: false, pause() { this.paused = true; audioPausedCount++; } };
  const sandbox = {
    window: null,
    parent: {
      postMessage(msg, targetOrigin) {
        postedToParent.push({ msg, targetOrigin });
      },
    },
    location: { search: "?lang=en&embed=1", pathname: "/assets/readme/lab/lab01_mel_rvq_codec.html" },
    URLSearchParams,
    document: {
      readyState: "complete",
      documentElement: { lang: "en", dataset: {}, classList: { add() {} }, getAttribute() { return ""; }, setAttribute() {} },
      body: { scrollHeight: 400 },
      querySelector() { return null; },
      querySelectorAll(sel) { return sel === "audio" ? [fakeAudioA, fakeAudioB] : []; },
      getElementById() { return null; },
      addEventListener(type, fn) {
        if (!docListeners[type]) docListeners[type] = [];
        docListeners[type].push(fn);
      },
    },
    addEventListener(type, fn) {
      if (!winListeners[type]) winListeners[type] = [];
      winListeners[type].push(fn);
    },
    setTimeout,
    clearTimeout,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Uint8Array,
    DataView,
  };
  sandbox.window = sandbox;
  const ctx = vm.createContext(sandbox);
  vm.runInContext(LAB_CORE_JS, ctx, { filename: "lab_core.js" });
  const core = ctx.LabCore;
  assert.equal(typeof core.registerWebAudioStopper, "function", "LabCore.registerWebAudioStopper must be exported");
  assert.equal(typeof core.claimAudio, "function", "LabCore.claimAudio must be exported");
  assert.equal(typeof core.pauseAllAudio, "function", "LabCore.pauseAllAudio must be exported");

  core.initThemeAndEmbed({ labId: "lab01" });
  core.registerWebAudioStopper(() => { webAudioStoppedCount++; });

  // Simulate <audio> play event -> must pause sibling <audio> and post omni-audio-claim to parent
  assert.ok(Array.isArray(docListeners.play) && docListeners.play.length >= 1, "lab_core.js must bind document play listener");
  for (const fn of docListeners.play) fn({ target: fakeAudioA });
  assert.equal(fakeAudioB.paused, true, "Playing one <audio> must pause sibling <audio>");
  assert.ok(
    postedToParent.some(p => p.msg && p.msg.type === "omni-audio-claim" && p.msg.sourceId === "lab01" && typeof p.msg.token === "string" && p.msg.token.length > 0),
    "Playing <audio> must send omni-audio-claim postMessage to window.parent"
  );

  // Simulate parent sending omni-audio-pause -> must pause all <audio> and run WebAudio stoppers
  fakeAudioA.paused = false;
  assert.ok(Array.isArray(winListeners.message) && winListeners.message.length >= 1, "lab_core.js must bind window message listener");
  for (const fn of winListeners.message) fn({ data: { type: "omni-audio-pause", reason: "other-frame" } });
  assert.equal(fakeAudioA.paused, true, "omni-audio-pause must pause all playing <audio> elements");
  assert.equal(webAudioStoppedCount, 1, "omni-audio-pause must invoke registered WebAudio stoppers");
  assert.ok(audioPausedCount >= 2, "Expected sibling and parent-paused audio pauses");
}

let failures = 0;
assert.ok(existsSync(fileUrl("lab_core.css")), "Missing lab_core.css");
assert.ok(existsSync(fileUrl("lab_core.js")), "Missing lab_core.js");
new vm.Script(LAB_CORE_JS, { filename: "lab_core.js" });
verifyLabCoreAudioMutexContract();

for (const lab of ACTIVE_LABS) {
  try {
    const html = readFileSync(fileUrl(lab.file), "utf8");
    const { scripts, modelScript } = checkStaticPolicy(lab, html);
    const summary = verifyLabModelInvariants(lab, modelScript);
    verifyBilingualDomAndInteractions(lab, html, scripts);
    console.log(`[PASS] ${lab.id} (${lab.file}): ${summary} | EN ?lang=en 0 CJK`);
  } catch (err) {
    failures++;
    console.error(`[FAIL] ${lab.id} (${lab.file}): ${err.message}`);
    if (VERBOSE && err.stack) console.error(err.stack);
  }
}

for (const sim of ACTIVE_SIMS) {
  try {
    const html = readFileSync(fileUrl(sim.file), "utf8");
    const { inlineScripts } = checkSimStaticPolicy(sim, html);
    verifySimEnglishZeroCjk(sim, html, inlineScripts);
    console.log(`[PASS] ${sim.id} (${sim.file}): 0 CDN, 0 autoplay, ${EXPECTED_TOOL_COUNT}-tool switcher OK | EN ?lang=en 0 CJK`);
  } catch (err) {
    failures++;
    console.error(`[FAIL] ${sim.id} (${sim.file}): ${err.message}`);
    if (VERBOSE && err.stack) console.error(err.stack);
  }
}

for (const shell of RETIRED_REDIRECTS) {
  try {
    verifyRetiredRedirectShell(shell);
    console.log(`[PASS] ${shell.id} (${shell.file}): 1-hop redirect shell -> ${shell.defaultTarget}`);
  } catch (err) {
    failures++;
    console.error(`[FAIL] ${shell.id} (${shell.file}): ${err.message}`);
    if (VERBOSE && err.stack) console.error(err.stack);
  }
}

const totalTools = ACTIVE_LABS.length + ACTIVE_SIMS.length;
if (failures > 0) {
  console.error(`\nLab verification FAILED (${failures}/${totalTools + RETIRED_REDIRECTS.length} items failed).`);
  process.exit(1);
}

console.log(`\nAll ${ACTIVE_LABS.length} interactive browser labs passed (+ ${ACTIVE_SIMS.length} micro-simulators; ${totalTools} active tools + ${RETIRED_REDIRECTS.length} retired redirects, v3=${IS_V3_ACTIVE}, ${CHECK_MODE ? "--check" : "run"} mode): 0 CDN links, 0 autoplay, ${EXPECTED_TOOL_COUNT}-tool switcher & postMessage audio mutex verified, 0 EN CJK leaks, all DSP/math & shared-gain WAV invariants verified.`);
