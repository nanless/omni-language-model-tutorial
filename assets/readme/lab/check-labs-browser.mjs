// Optional browser integration check across all manifest-active interactive tools
// (Step A: 17 tools = 6 labs + 11 sims; v3 active: 14 active tools + 4 1-hop redirect shells).
// Requires Node 22+ and Chrome/Chromium. No npm installs.
// Uses an anonymous CDP pipe and a fresh profile. No connection to running browsers.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { once } from "node:events";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const winChromeCandidates = process.platform === "win32"
  ? [
      process.env.PROGRAMFILES || "C:\\Program Files",
      process.env["PROGRAMFILES(X86)"] || "C:\\Program Files (x86)",
      process.env.LOCALAPPDATA || "",
    ].filter(Boolean).flatMap(root => [
      join(root, "Google", "Chrome", "Application", "chrome.exe"),
      join(root, "Chromium", "Application", "chrome.exe"),
      join(root, "Microsoft", "Edge", "Application", "msedge.exe"),
    ])
  : [];
const chrome = process.env.CHROME_BIN || [
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
  ...winChromeCandidates,
].find(existsSync);
assert(chrome && existsSync(chrome), "Set CHROME_BIN to the Chrome executable.");
const here = new URL(".", import.meta.url);
const manifest = JSON.parse(readFileSync(new URL("../../../scripts/book_manifest.json", import.meta.url), "utf8"));
const isV3Active = manifest?.v3_architecture?.active === true;
const retiredMap =
  manifest?.v3_architecture?.retired_lab_redirects && typeof manifest.v3_architecture.retired_lab_redirects === "object"
    ? manifest.v3_architecture.retired_lab_redirects
    : {};
const isRedirectShellOnDisk = file => {
  const url = new URL(file, here);
  if (!existsSync(url)) return false;
  const html = readFileSync(url, "utf8");
  return Buffer.byteLength(html, "utf8") < 1500 && /http-equiv\s*=\s*["']?refresh["']?/i.test(html);
};
const retiredFileSet = new Set(
  Object.keys(retiredMap).filter(file => isV3Active || isRedirectShellOnDisk(file))
);

const labs = (Array.isArray(manifest.browser_labs) ? manifest.browser_labs : [])
  .filter(entry => entry && entry.authored !== false)
  .map((entry, idx) => ({ kind: "lab", id: String(entry.id), index: idx + 1, file: basename(String(entry.file || "")) }))
  .filter(item => item.file && !retiredFileSet.has(item.file));
const sims = (Array.isArray(manifest.micro_simulators) ? manifest.micro_simulators : [])
  .filter(entry => entry && entry.authored !== false)
  .map(entry => ({ kind: "sim", id: String(entry.id), index: 0, file: basename(String(entry.file || "")) }))
  .filter(item => item.file && !retiredFileSet.has(item.file));
if (!sims.some(s => s.id === "sim21") && existsSync(new URL("sim21_token_packing_mask_formats.html", here))) {
  sims.push({ kind: "sim", id: "sim21", index: 0, file: "sim21_token_packing_mask_formats.html" });
}

assert.ok(labs.length >= 6, `Expected >=6 active labs from book_manifest.json, found ${labs.length}`);
assert.ok(sims.length >= 8, `Expected >=8 active micro-simulators from book_manifest.json, found ${sims.length}`);
const allTools = [...labs, ...sims];
for (const tool of allTools) {
  assert.ok(existsSync(new URL(tool.file, here)), `Missing active tool HTML on disk: ${tool.file}`);
}

const redirectTools = Object.entries(retiredMap)
  .filter(([file]) => retiredFileSet.has(file))
  .map(([file, spec]) => ({
    id: String(spec.id || file.slice(0, 5)),
    file,
    defaultTarget: String(spec.default_target || ""),
    defaultTargetFile: basename(String(spec.default_target_path || String(spec.default_target || "").split("?")[0])),
    defaultTab: String(spec.default_tab || ""),
    tabRoutes: spec.tab_routes && typeof spec.tab_routes === "object" ? spec.tab_routes : {},
    preserveParams: Array.isArray(spec.preserve_params) ? spec.preserve_params : ["lang", "embed", "theme"],
  }));

const profile = mkdtempSync(join(tmpdir(), "omni-lab-check-"));
const ownGroup = process.platform !== "win32";
const proc = spawn(chrome, [
  "--headless=new", "--renderer-process-limit=2", "--mute-audio", "--autoplay-policy=no-user-gesture-required", "--disable-background-networking", "--disable-sync",
  "--disable-extensions", "--no-first-run", "--no-default-browser-check", "--disable-component-update",
  "--remote-debugging-pipe", "--host-resolver-rules=MAP * ~NOTFOUND", "--user-data-dir=" + profile, "about:blank"
], { detached: ownGroup, stdio: ["ignore", "ignore", "pipe", "pipe", "pipe"] });
const stopped = once(proc, "exit");
const pending = new Map(), errors = [];
let lastError = "", id = 0, buffer = "";
proc.stderr.setEncoding("utf8").on("data", s => { lastError = (lastError + s).slice(-1500); });
proc.stdio[4].setEncoding("utf8").on("data", chunk => {
  const frames = (buffer + chunk).split("\0");
  buffer = frames.pop();
  for (const frame of frames) {
    const msg = JSON.parse(frame);
    if (pending.has(msg.id)) pending.get(msg.id)(msg);
    if (msg.method === "Runtime.exceptionThrown") errors.push(msg.params.exceptionDetails);
    if (msg.method === "Runtime.consoleAPICalled" && (msg.params.type === "warning" || msg.params.type === "error")) {
      const text = (msg.params.args || []).map(a => a.value ?? a.description ?? a.type).join(" ");
      errors.push(`Console ${msg.params.type}: ${text}`);
    }
    if (msg.method === "Log.entryAdded" && (msg.params.entry?.level === "warning" || msg.params.entry?.level === "error")) {
      errors.push(`Log ${msg.params.entry.level} (${msg.params.entry.source}): ${msg.params.entry.text}`);
    }
    if (msg.method === "Network.requestWillBeSent" && /^https?:/.test(msg.params.request.url)) {
      errors.push("Unexpected request " + msg.params.request.url);
    }
  }
});
function send(method, params = {}, sessionId) {
  return new Promise((resolve, reject) => {
    const seq = ++id;
    const timer = setTimeout(() => {
      pending.delete(seq);
      reject(new Error(method + " timed out. " + lastError));
    }, 60000);
    pending.set(seq, msg => {
      clearTimeout(timer);
      pending.delete(seq);
      if (msg.error) reject(new Error(method + ": " + msg.error.message));
      else resolve(msg.result);
    });
    proc.stdio[3].write(JSON.stringify({ id: seq, method, params, sessionId }) + "\0");
  });
}

// Runs within the checked file. Assertions read the rendered DOM, never the model functions.
async function replay(toolId, lang, expectedSwitcherCount) {
  const names = [], other = lang === "en" ? "zh-CN" : "en";
  const require = (ok, message) => { if (!ok) throw new Error(message); };
  function el(selector) {
    const item = document.querySelector(selector);
    require(item, "Missing " + selector);
    return item;
  }
  const read = key => el("#" + key).textContent.trim().replace(/\s+/g, " ");
  const visible = e => e.getClientRects().length > 0 && getComputedStyle(e).visibility !== "hidden";
  function click(selector) {
    const item = el(selector);
    require(visible(item) && !item.disabled, "Inactive " + selector);
    item.click();
  }
  function slide(key, value) {
    const input = el("#" + key);
    require(visible(input), "Hidden " + key);
    input.value = String(value);
    for (const event of ["input", "change"]) input.dispatchEvent(new Event(event, { bubbles: true }));
    require(Math.abs(+input.value - value) < 1e-6, key + " rejected " + value);
  }
  const isLangSwitchControl = node => Boolean(node && (node.id === "langBtn" || node.id === "embedLangBtn" || node.closest?.("#langBtn, #embedLangBtn")));
  const isSim12AllowedNode = node => {
    if (toolId !== "sim12" || !node) return false;
    return Boolean(node.closest?.("#refInput, #hypInput, #refNormPreview, #hypNormPreview, #diffFlow, #rawDiffFlow, #dpMatrixWrap, .switch-ex, #diagBox"));
  };
  function bodyTextForCjkCheck() {
    if (toolId === "sim12") {
      // Sim-12 intentionally displays CJK-English code-switching sample utterances even in EN UI mode.
      const clone = document.body.cloneNode(true);
      for (const sel of [
        "script", "style", "#langBtn", "#embedLangBtn", "#refInput", "#hypInput", "#refNormPreview", "#hypNormPreview",
        "#diffFlow", "#rawDiffFlow", "#dpMatrixWrap", ".switch-ex", "#diagBox"
      ]) {
        for (const node of clone.querySelectorAll(sel)) node.remove();
      }
      return clone.textContent || "";
    }
    const langBtnText = document.querySelector("#langBtn") ? read("langBtn") : "";
    let text = document.body.innerText;
    if (langBtnText) text = text.replaceAll(langBtnText, "");
    const embedLang = document.querySelector("#embedLangBtn");
    if (embedLang && embedLang.textContent.trim()) {
      text = text.replaceAll(embedLang.textContent.trim(), "");
    }
    return text;
  }
  function state(name, expected = {}, locale = lang, opts = {}) {
    names.push(name);
    require(document.documentElement.lang === locale && !navigator.onLine, name + " language or network");
    const favicon = document.querySelector('link[rel="icon"]');
    require(favicon && (favicon.getAttribute("href") || "").startsWith("data:image/svg+xml,"), name + " missing inline SVG favicon");
    const root = locale === "en" ? "../../../site_en/" : "../../../site/";
    const links = document.querySelectorAll("a[data-site-page]");
    require(links.length >= 2 && el("a.back-pill").dataset.sitePage === "index.html", "Missing navigation");
    for (const a of links) require(a.getAttribute("href") === root + a.dataset.sitePage, "Bad link " + a.href);
    const overviewLink = el("#labOverviewLink");
    require(overviewLink.dataset.sitePage === "labs.html", "Missing labs.html overview link");
    const switcher = el("#labToolSwitcher");
    const runtimeExpectedCount = (window.LabCore && typeof window.LabCore.getActiveTools === "function")
      ? window.LabCore.getActiveTools().length
      : expectedSwitcherCount;
    require(switcher.querySelectorAll("option").length === runtimeExpectedCount, "Expected " + runtimeExpectedCount + " options in #labToolSwitcher");
    const body = document.body.innerText;
    if (locale === "en") {
      require(!/\p{Script=Han}/u.test(document.title), "CJK leak in document.title " + name + ": " + document.title);
      for (const node of document.querySelectorAll("[aria-label], [title], [placeholder], [alt]")) {
        if (isLangSwitchControl(node) || isSim12AllowedNode(node)) continue;
        for (const attr of ["aria-label", "title", "placeholder", "alt"]) {
          const val = node.getAttribute(attr) || "";
          require(!/\p{Script=Han}/u.test(val), "CJK leak in " + attr + " (" + (node.id || node.tagName) + ") " + name + ": " + val);
        }
      }
      for (const node of document.querySelectorAll("label, button, th, caption, summary")) {
        if (!visible(node) || isLangSwitchControl(node) || isSim12AllowedNode(node)) continue;
        let txt = (node.innerText || node.textContent || "").trim();
        if (toolId === "sim12" && node.querySelector && node.querySelector(".switch-ex")) {
          const cloned = node.cloneNode(true);
          for (const ex of cloned.querySelectorAll(".switch-ex")) ex.remove();
          txt = (cloned.textContent || "").trim();
        }
        require(!/\p{Script=Han}/u.test(txt), "CJK leak in <" + node.tagName.toLowerCase() + "> (" + (node.id || "") + ") " + name + ": " + txt.slice(0, 80));
      }
      for (const grp of switcher.querySelectorAll("optgroup")) {
        require(!/\p{Script=Han}/u.test(grp.getAttribute("label") || ""), "CJK leak in switcher optgroup " + name);
      }
      for (const opt of switcher.querySelectorAll("option")) {
        require(!/\p{Script=Han}/u.test(opt.textContent || ""), "CJK leak in switcher option " + name + ": " + opt.textContent);
      }
      require(!/\p{Script=Han}/u.test(bodyTextForCjkCheck()), "CJK leak " + name);
    }
    require(!/\b(?:NaN|Infinity)\b/.test(body), "Nonfinite " + name);
    require(document.documentElement.scrollWidth <= innerWidth + 1, "Page overflow " + name);
    for (const player of document.querySelectorAll("audio")) {
      const rawSrc = player.getAttribute("src") || "";
      const isV2Static = rawSrc.startsWith("../../audio/v2/") && player.getAttribute("preload") === "none";
      const isRealVoiceStatic = rawSrc.startsWith("../../audio/real_voice/") && /\.wav(?:[?#]|$)/i.test(rawSrc) && player.getAttribute("preload") === "none";
      const isRealBenchStatic = rawSrc.startsWith("../../audio/real_bench/") && /\.(?:ogg|opus|wav)(?:[?#]|$)/i.test(rawSrc) && player.getAttribute("preload") === "none";
      const isV4RealStatic = rawSrc.startsWith("../../audio/v4_real/") && /\.(?:wav|ogg|opus|flac|mp3)(?:[?#]|$)/i.test(rawSrc) && player.getAttribute("preload") === "none";
      const isBlob = player.src.startsWith("blob:");
      require(player.paused && !player.autoplay && (isBlob || isV2Static || isRealVoiceStatic || isRealBenchStatic || isV4RealStatic), "Audio " + (player.id || rawSrc));
    }
    if (!opts.skipPlotCheck) {
      const plots = [...document.querySelectorAll("canvas")].filter(visible);
      const svgs = [...document.querySelectorAll("svg")].filter(visible);
      require(plots.length > 0 || svgs.length > 0, "Missing live plot " + name);
      const probeCanvas = document.createElement("canvas");
      const probeCtx = probeCanvas.getContext("2d", { willReadFrequently: true });
      for (const plot of plots) {
        const { width, height } = plot;
        if (width === 0 || height === 0) throw new Error("Zero-sized canvas " + plot.id);
        probeCanvas.width = width;
        probeCanvas.height = height;
        probeCtx.clearRect(0, 0, width, height);
        probeCtx.drawImage(plot, 0, 0);
        const rgba = new Uint32Array(probeCtx.getImageData(0, 0, width, height).data.buffer);
        require(rgba.some(pixel => pixel !== rgba[0]), "Blank " + plot.id);
      }
      for (const svg of svgs) {
        require(svg.children.length > 0, "Empty SVG " + (svg.id || name));
      }
    }
    for (const [key, wanted] of Object.entries(expected)) {
      const value = read(key);
      require(visible(el("#" + key)) && (typeof wanted === "string" ? wanted === value : wanted.test(value)),
        name + " " + key + " got " + value + ", expected " + wanted);
    }
  }
  function tab(key) {
    require(el("#tab-" + key).ariaSelected === "true" && visible(el("#panel-" + key)), "Tab " + key);
  }
  async function awaitSpeech() {
    click("#runBtn");
    for (let i = 0; i < 180; i++) {
      if (read("playheadBadge").includes("SPEAK")) return;
      await new Promise(resolve => setTimeout(resolve, 25));
    }
    throw new Error(read("playheadBadge"));
  }

  if (toolId === "lab01") {
    state("default", { outBitrate: "256 kbps" });
    click("#toneToggle"); click('[data-q="1"]');
    state("tone-Q1", { outBitrate: "75 bps", outSnr: "3.56 dB", outF0: "26.9%" });
    click('[data-q="8"]');
    state("tone-Q8", { outBitrate: "600 bps", outSnr: "12.69 dB", outF0: "97.6%" });
    const rms = read("pcmMeasurement");
    click("#phaseToggle");
    require(read("pcmMeasurement") !== rms, "Fixed perturbation was ignored");
    state("fixed", { outSnr: "12.69 dB" });
    slide("qRange", 0);
    state("fixed-Q1", { outBitrate: "75 bps" });
    click("#resetBtn");
    require(!el("#toneToggle").checked && !el("#phaseToggle").checked, "Tone reset");
    state("reset", { outBitrate: "256 kbps" });
  } else if (toolId === "lab02") {
    state("default", { outSteps: /^382 /, outKv: /47\.8 MiB/, sameDuration: /3000 .*382 / });
    click("#stepBtn");
    state("step", { stepBadge: "Step 6 / 11" });
    click("#ceToggle");
    state("flatten-600s", { outSteps: /^360,?000 /, outKv: /43\.95 GiB/, sameDuration: /360000 .*45007 / });
    click("#ceToggle"); click('[data-mode="tmrope"]');
    state("TM-RoPE40", { outLatency: /^(未给定|N\/A)$/ });
    click('[data-mode="tmrope80"]');
    state("TM-RoPE80", { outLatency: "234 ms", outSteps: /^4,?320 / });
    click('[data-mode="flatten"]'); click('[data-dur="120"]');
    state("fixed-flat", { outLatency: "150 ms", outSteps: /^12,?000 / });
    click('[data-mode="delay"]');
    state("fixed-delay", { outSteps: /^1,?507 / });
    click("#resetBtn");
    state("reset-step", { stepBadge: "Step 1 / 11" });
  } else if (toolId === "lab03") {
    state("default", { cfgVal: "2.0", outClip: "0.0%" });
    click("#ceCfgToggle");
    state("cfg8", { cfgVal: "8.0", outClip: "42.0%", trajectoryStats: /6\/9/, pcmStats: /[1-9]\d*\/\d+/ });
    slide("nfeRange", 32);
    state("cfg8-32", { outClip: "42.0%", trajectoryStats: /\/33/ });
    click("#ceCollapseToggle");
    state("euler2", { outErr: "3.97" });
    click('[data-mode="meanflow"]');
    state("meanflow", { outErr: "0.00" });
    click("#resetBtn");
    state("reset", { cfgVal: "2.0", nfeVal: /^8 /, pcmStats: / 0\/\d+/ });
    click("#tab-mdlm"); tab("mdlm");
    state("tab-mdlm", { outElboEq: /2\.7726/ });
    click("#ceOneStepBtn"); state("mdlm-ce-onestep");
    click("#tab-sigma"); tab("sigma");
    state("tab-sigma");
    click("#ceUnstableBtn2"); state("sigma-ce-unstable");
    click("#sigmaResetBtn");
    click("#tab-flow"); tab("flow");
  } else if (toolId === "lab04") {
    const idle = { playheadBadge: /IDLE$/, budgetNote: /= 1150 ms/ };
    state("default", idle);
    click("#bargeBtn"); state("idle-guard", idle);
    click("#cafeToggle"); state("cafe", { summaryBox: /9[～–]10/ });
    await awaitSpeech(); state("cascade-speak", { playheadBadge: /SPEAK$/ });
    click("#bargeBtn"); state("cascade-backchannel", { playheadBadge: /ROLLBACK$/ });
    click('[data-mode="duplex"]'); await awaitSpeech();
    state("duplex-speak", { playheadBadge: /SPEAK$/, budgetNote: /= 320 ms/ });
    click("#bargeBtn"); state("duplex-backchannel", { playheadBadge: /DUAL$/ });
    click("#cafeToggle"); click("#bargeBtn"); state("duplex-barge", { playheadBadge: /ROLLBACK$/ });
    slide("netRange", 200); state("net", { budgetNote: /= 440 ms/ });
    click("#resetBtn"); state("reset", idle);
    click("#tab-microscope"); tab("microscope");
    state("tab-microscope");
    click("#scnBackchannel"); state("micro-bc");
    click("#ceNoAecLoop"); state("micro-aec");
    click("#microResetBtn");
    click("#tab-v2v"); tab("v2v");
    click("#cafeToggle");
  } else if (toolId === "lab05") {
    state("default", { outMos: "4.41", valWer: "4.36%", explainWer: /β_KL=0\.0250/ });
    const label = key => el('[data-i18n="' + key + '"]').innerText;
    require(/模拟自然度|Simulated naturalness/.test(label("kMos")), "Missing simulated naturalness label");
    click("#duplexDetails summary");
    state("duplex-mask", { valLeak: "0.0000", outFcdr: "78.1%" });
    require(/模拟推理|Simulated reasoning/.test(label("kFcdr")), "Misleading benchmark label");
    require(/共享参数|Shared weights/.test(label("gLeak")), "Missing shared-parameter caveat");
    require(/OpenBookQA.*73\.7%.*MMSU.*56\.2%/.test(label("gFcdr")), "Table 4 mismatch");
    click("#maskToggle");
    state("duplex-global", { valLeak: "0.1000" });
    click("#maskToggle");
    click("#duplexDetails summary");
    const sigma = L => Math.sqrt((0.1 * 1.15 ** 2 + 0.00025 ** 2) / L).toFixed(6);
    click("#tab-gspo"); tab("gspo");
    state("gspo", { gspoTheory: new RegExp(sigma(128)), outMaxSpike: "1.079×", outGspo: "31.3×" });
    require(/0\.00025.*10%/.test(label("t3Analogy")), "Missing simulation settings");
    require(/正优势.*负优势|positive advantage.*negative advantage/i.test(label("gMaxSpike")), "Clipping sign missing");
    click('[data-clip="token"]');
    state("token-max", { outMaxSpike: "44.2×", subMaxSpike: /1\.079×/ });
    click('[data-clip="gspo"]');
    click('[data-seqlen="512"]');
    state("L512", { gspoTheory: new RegExp(sigma(512)), badgeGspo: /L=512/ });
    click("#tab-diffro"); tab("diffro"); state("diffro", { tgVal: "1.00" });
    slide("tgRange", 0.5);
    state("T0.5", { subStVar: /^2\.53×/, explainDiffro: /2\.53/ });
    slide("tgRange", 0.05);
    state("cold", { tgVal: "0.05", diffroRuns: /0\.05/, outDiff: /^\d+\.\d+×/ });
    slide("tgRange", 3); state("hot", { tgVal: "3.00" });
    click("#ceABtn"); tab("grpo"); state("ceA-GRPO", { outCol: /^100/, outAdv: /^0(?:\.0+)?$/ });
    slide("pRange", 0.5);
    state("forced-tie", { outCol: "0.78125%", outColBar: "0.78125%", outEff: "99.21875%", outAdv: "0.000" });
    require(label("gAdv").includes("KL"), "Missing KL caveat");
    click('[data-g="2"]');
    state("G2-minimum", { outCol: "50.00%", outEff: "50.00%", explainGrpo: /50\.00%/ });
    slide("sigRange", 0.24);
    state("G2-spread", { outCol: "50.00%", outAdv: "1.000" });
    click('[data-g="16"]');
    state("G16-minimum", { outCol: "0.00305%" });
    click("#ceBBtn"); tab("wer"); state("ceB-WER", { outMos: "3.27", valWer: "2.87%", explainWer: /β_KL=0\.0010/ });
    click("#resetBtn"); state("reset", { outMos: "4.41" });
    require(read("tgVal") === "1.00" && read("badgeGspo").includes("L=128"), "Lab 5 reset");
  } else if (toolId === "lab06") {
    const baseline = { outVram: "10.31 GiB", outStreams: /^140\b/, outPesq: "2.99", outSisdr: "19.62 dB" };
    state("default", baseline);
    require(/50k.*2\.99.*2\.32.*FP32.*3\.21.*3\.16/.test(read("vocPunchline")), "Training stages mixed");
    click('[data-voc="fp16"]');
    state("fp16-unreported", { outPesq: "—", outSisdr: "—", paExplain: /^FP16.*FP32/ });
    click('[data-voc="int8"]');
    state("int8", { outPesq: "2.74", outSisdr: "18.42 dB", paExplain: /^INT8(?=.*50k)(?=.*2\.74)(?=.*18\.42 dB)/ });
    click('[data-voc="tmimi"]');
    click('[data-llm="int4"]');
    click('[data-enc="int4"]');
    state("toy-probes", { valLex: "100.0%", outSer: "55.0%", valFric: "-2.06 dB" });
    click("#resetBtn");
    slide("targetRange", 141);
    state("over-budget", { ...baseline, outTarget: /141.*(超出|exceeds)/ });
    click("#tab-6b"); tab("6b"); state("FOA", { outDoa: "+45.0°" });
    click("#btnLiveSpatialAudio"); state("live-spatial-on");
    slide("azRange", -45); state("live-spatial-pan");
    click("#btnLiveSpatialAudio"); state("live-spatial-off");
    click("#ceBBtn"); tab("6b"); state("ceB-mono", { outDoa: /无解|N\/A/, outInt: "0.000" });
    click("#ceABtn"); tab("6a"); state("ceA-INT4", { outPesq: "2.32", outSisdr: "15.82 dB", outStreams: /^140\b/ });
    click("#resetBtn"); state("reset", { ...baseline, outTarget: /^140 / });
  } else if (toolId === "sim01") {
    state("default");
    click("#tabBtnA"); state("tabA");
    click("#presetACh00"); state("presetCh00");
    click("#btnPlayAliasAudio"); state("alias-audio-on");
    click("#btnPlayAliasAudio"); state("alias-audio-off");
    click("#tabBtnB"); state("tabB");
    click("#tabBtnC"); state("tabC");
    click("#tabBtnMelRf"); state("tabMelRf");
    click('[data-mel-preset="qwen128"]'); state("mel-qwen128");
    click("#deadBandCeToggle"); state("mel-deadband-ce");
    click("#tab-rf"); tab("rf"); state("mel-tab-rf");
    click('[data-rf-preset="wav2vec2"]'); state("rf-wav2vec2");
    click("#tabBtnAll");
    click("#resetAllBtn"); state("reset");
  } else if (toolId === "sim02") {
    state("default");
    click('[data-mel-preset="qwen128"]'); state("qwen128");
    click("#deadBandCeToggle"); state("deadband-ce");
    click("#tab-rf"); tab("rf"); state("tab-rf");
    click('[data-rf-preset="wav2vec2"]'); state("wav2vec2");
    click("#resetBtn"); state("reset");
  } else if (toolId === "sim04") {
    state("default", { outCtcGreedy: /SEE/ });
    click('[data-ctc-preset="book"]'); state("book");
    click("#tab-rnnt"); tab("rnnt"); state("rnnt");
    click('[data-rnnt-preset="fast_ugt"]'); state("fast-ugt");
    click('[data-tdt-mode="tdt4"]'); state("tdt4");
    click("#resetBtnTop"); state("reset");
  } else if (toolId === "sim09") {
    state("default", { outEnt: /\d+\.\d+/ });
    click("#ceMixBtn"); tab("mix"); state("ce-mix");
    click("#ceReplayBtn"); tab("replay"); state("ce-replay", { subHarm: /漂移上界|Drift bound/ });
    click("#ceDpoBtn"); tab("dpo"); state("ce-dpo", { outDpo: /^-/ });
    click("#resetBtn"); state("reset");
  } else if (toolId === "sim12") {
    state("default", { outWer: "100.00%", outMer: "61.54%" });
    click("#sw_caseFold"); state("caseFold", { outMer: "46.15%" });
    click("#allOnBtn"); state("allOn", { outWer: "0.00%", outMer: "0.00%" });
    click("#sw_asymmetric"); state("asymmetric");
    click("#resetBtn"); state("reset", { outWer: "100.00%", outMer: "61.54%" });
  } else if (toolId === "sim13") {
    state("default", { outGen1: /%/, outGen3: /%/ });
    click("#ceWmBtn"); tab("wm"); state("ce-wm");
    click("#ceMcBtn"); tab("mc"); state("ce-mc", { outF1Shift: /1008\.\d+\s*Hz/ });
    click("#ceLawBtn"); tab("law"); state("ce-law", { outVerdict: /NON_COMPLIANT/ }, lang, { skipPlotCheck: true });
    click("#resetBtn"); click("#tab-wm"); tab("wm"); state("reset");
  } else if (toolId === "sim14") {
    state("default", { outElboEq: /2\.7726/ });
    click("#ceOneStepBtn"); tab("mdlm"); state("ce-onestep");
    click("#ceUnstableBtn"); tab("sigma"); state("ce-unstable");
    click("#resetBtn"); state("reset");
  } else if (toolId === "sim16") {
    state("default");
    click("#ceLeadBtn"); tab("sync"); state("ce-lead");
    click("#ceChunkBtn"); tab("estop"); state("ce-chunk", { outStopDist: /50\.92/ });
    click("#resetBtn"); state("reset");
  } else if (/^sim\d{2}$/.test(toolId)) {
    const sampleCanvasHash = () => {
      const canvases = [...document.querySelectorAll("canvas")].filter(visible);
      const probe = document.createElement("canvas");
      const pctx = probe.getContext("2d", { willReadFrequently: true });
      let hash = 0;
      for (const c of canvases) {
        if (!c.width || !c.height) continue;
        probe.width = Math.min(c.width, 160);
        probe.height = Math.min(c.height, 90);
        pctx.clearRect(0, 0, probe.width, probe.height);
        pctx.drawImage(c, 0, 0, probe.width, probe.height);
        const data = pctx.getImageData(0, 0, probe.width, probe.height).data;
        const step = Math.max(4, Math.floor(data.length / 256) * 4);
        for (let i = 0; i < data.length; i += step) {
          hash = ((hash * 31) + data[i] + (data[i + 1] << 8) + (data[i + 2] << 16)) | 0;
        }
      }
      return `${canvases.length}:${hash}`;
    };
    const snapshot = () => ({
      text: document.body.innerText,
      canvas: sampleCanvasHash(),
      states: [...document.querySelectorAll("button, input, select")]
        .filter(visible)
        .map(n => `${n.className}|${n.getAttribute("aria-pressed") || ""}|${n.getAttribute("aria-selected") || ""}|${n.value || ""}|${Boolean(n.checked)}`)
        .join(";")
    });
    const hasVisiblePlot = () => (
      [...document.querySelectorAll("canvas")].some(visible) ||
      [...document.querySelectorAll("svg")].some(visible)
    );
    const changed = (before, after) => (
      before.text !== after.text || before.canvas !== after.canvas || before.states !== after.states
    );

    state("default");
    require([...document.querySelectorAll("canvas")].some(visible), toolId + " missing visible rendered <canvas>");

    let responded = false;

    // 1. Cycle through ARIA tabs if present, verifying each tab's DOM/Canvas & EN zero-CJK
    const roleTabs = [...document.querySelectorAll('[role="tab"]')].filter(t => visible(t) && !t.disabled);
    if (roleTabs.length > 1) {
      for (let i = 1; i < roleTabs.length; i++) {
        const before = snapshot();
        roleTabs[i].click();
        state(`tab-${i}`, {}, lang, { skipPlotCheck: !hasVisiblePlot() });
        if (changed(before, snapshot())) responded = true;
      }
      roleTabs[0].click();
      state("tab-0", {}, lang, { skipPlotCheck: !hasVisiblePlot() });
    }

    // 2. Exercise first visible range slider if present
    const rangeInputs = [...document.querySelectorAll('input[type="range"]')].filter(r => visible(r) && !r.disabled);
    if (rangeInputs.length > 0) {
      const r = rangeInputs[0];
      const min = r.min !== "" ? Number(r.min) : 0;
      const max = r.max !== "" ? Number(r.max) : 100;
      const cur = Number(r.value);
      if (Number.isFinite(min) && Number.isFinite(max) && max > min) {
        let target = (cur - min) < (max - min) * 0.5
          ? min + (max - min) * 0.75
          : min + (max - min) * 0.25;
        const step = r.step && r.step !== "any" ? Number(r.step) : 1;
        if (Number.isFinite(step) && step > 0) {
          target = min + Math.round((target - min) / step) * step;
          target = Math.max(min, Math.min(max, Number(target.toFixed(6))));
        }
        if (Math.abs(target - cur) < 1e-9) {
          target = Math.abs(max - cur) > Math.abs(min - cur) ? max : min;
        }
        const before = snapshot();
        r.value = String(target);
        for (const ev of ["input", "change"]) r.dispatchEvent(new Event(ev, { bubbles: true }));
        state("range-interact", {}, lang, { skipPlotCheck: !hasVisiblePlot() });
        if (changed(before, snapshot())) responded = true;
      }
    }

    // 3. Exercise up to 2 visible interactive control buttons (excluding nav/lang/theme/download/audio buttons)
    const skipBtnRe = /(?:^|\b)(?:lang|theme|dark|light|download|export|print|share|audio|play|pause|stop|mute|reset)(?:\b|$)|语言|中文|english|主题|下载|导出|播放|暂停|静音|复位|重置/i;
    const isResetBtn = b => /(?:reset|复位|重置)/i.test(`${b.id} ${b.textContent} ${b.getAttribute("aria-label") || ""}`);
    const controlBtns = [...document.querySelectorAll("button")].filter(b => {
      if (!visible(b) || b.disabled) return false;
      if (b.getAttribute("role") === "tab") return false;
      if (b.closest("#topNav, .top-nav, #labSwitcherGroup")) return false;
      const meta = `${b.id} ${b.textContent.trim()} ${b.getAttribute("aria-label") || ""}`;
      return !skipBtnRe.test(meta);
    });
    const preferredBtns = [
      ...controlBtns.filter(b => !b.classList.contains("active") && b.getAttribute("aria-pressed") !== "true"),
      ...controlBtns.filter(b => b.classList.contains("active") || b.getAttribute("aria-pressed") === "true"),
    ];
    for (let i = 0; i < Math.min(2, preferredBtns.length); i++) {
      const btn = preferredBtns[i];
      if (!visible(btn) || btn.disabled) continue;
      const before = snapshot();
      btn.click();
      state(`btn-${i + 1}`, {}, lang, { skipPlotCheck: !hasVisiblePlot() });
      if (changed(before, snapshot())) responded = true;
    }

    require(rangeInputs.length > 0 || controlBtns.length > 0 || roleTabs.length > 1, toolId + " missing interactive controls");
    require(responded, toolId + " UI did not respond to range/button interaction");

    // 4. Click reset button if available
    const resetBtn = [...document.querySelectorAll("button")].find(b => visible(b) && !b.disabled && isResetBtn(b));
    if (resetBtn) {
      resetBtn.click();
      state("reset", {}, lang, { skipPlotCheck: !hasVisiblePlot() });
    }
  } else {
    throw new Error("Unhandled toolId: " + toolId);
  }

  const extra = toolId === "lab04" ? { summaryBox: /9[～–]10/ } : {};
  click("#langBtn"); state("switch", extra, other);
  click("#langBtn"); state("roundtrip", extra);
  return names;
}

// Verifies ?embed=1 compact focus mode (concise .guide-card visible, 0 overflow, ?tab=... activation).
function verifyEmbedFocus(toolId, focusTab) {
  const require = (ok, message) => { if (!ok) throw new Error(message); };
  const visible = e => Boolean(e) && e.getClientRects().length > 0 && getComputedStyle(e).visibility !== "hidden" && getComputedStyle(e).display !== "none";
  require(document.documentElement.classList.contains("lab-embed"), toolId + " missing html.lab-embed");
  require(document.documentElement.scrollWidth <= innerWidth + 1, toolId + " embed overflow (" + document.documentElement.scrollWidth + " > " + innerWidth + ")");
  require(!/\b(?:NaN|Infinity)\b/.test(document.body.innerText), toolId + " nonfinite in embed");
  const guide = document.querySelector(".guide-card");
  if (guide) {
    require(visible(guide), toolId + " .guide-card must remain visible (concise hint) in ?embed=1");
  }
  for (const player of document.querySelectorAll("audio")) {
    const rawSrc = player.getAttribute("src") || "";
    const isV2Static = rawSrc.startsWith("../../audio/v2/") && player.getAttribute("preload") === "none";
    const isRealVoiceStatic = rawSrc.startsWith("../../audio/real_voice/") && /\.wav(?:[?#]|$)/i.test(rawSrc) && player.getAttribute("preload") === "none";
    const isRealBenchStatic = rawSrc.startsWith("../../audio/real_bench/") && /\.(?:ogg|opus|wav)(?:[?#]|$)/i.test(rawSrc) && player.getAttribute("preload") === "none";
    const isV4RealStatic = rawSrc.startsWith("../../audio/v4_real/") && /\.(?:wav|ogg|opus|flac|mp3)(?:[?#]|$)/i.test(rawSrc) && player.getAttribute("preload") === "none";
    const isBlob = player.src.startsWith("blob:");
    require(player.paused && !player.autoplay && (isBlob || isV2Static || isRealVoiceStatic || isRealBenchStatic || isV4RealStatic), toolId + " embed audio " + (player.id || rawSrc));
  }
  if (focusTab) {
    const btn = document.getElementById(focusTab.tabId);
    const panel = document.getElementById(focusTab.panelId);
    require(btn && btn.getAttribute("aria-selected") === "true", toolId + " ?tab=" + focusTab.query + " did not select " + focusTab.tabId);
    require(visible(panel), toolId + " ?tab=" + focusTab.query + " panel not visible: " + focusTab.panelId);
  }
  return focusTab ? `embed+tab=${focusTab.query}` : "embed";
}

const EMBED_FOCUS_TABS = {
  lab03: { query: "mdlm", tabId: "tab-mdlm", panelId: "panel-mdlm" },
  lab04: { query: "microscope", tabId: "tab-microscope", panelId: "panel-microscope" },
  lab05: { query: "gspo", tabId: "tab-gspo", panelId: "panel-gspo" },
  lab06: { query: "spatial", tabId: "tab-6b", panelId: "panel-6b" },
  sim01: { query: "mel_rf", tabId: "tabBtnMelRf", panelId: "modMelRf" },
  sim02: { query: "rf", tabId: "tab-rf", panelId: "panel-rf" },
  sim04: { query: "rnnt", tabId: "tab-rnnt", panelId: "panel-rnnt" },
  sim09: { query: "replay", tabId: "tab-replay", panelId: "panel-replay" },
  sim13: { query: "mc", tabId: "tab-mc", panelId: "panel-mc" },
  sim14: { query: "sigma", tabId: "tab-sigma", panelId: "panel-sigma" },
  sim16: { query: "estop", tabId: "tab-estop", panelId: "panel-estop" },
  sim19: { query: "grpo", tabId: "tab-grpo", panelId: "panel-grpo" },
  sim21: { query: "labels", tabId: "tab-labels", panelId: "panel-labels" },
};

try {
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  const page = (method, args) => send(method, args, sessionId);
  for (const domain of ["Page", "Network", "Runtime", "Log"]) await page(domain + ".enable");
  await page("Network.setBlockedURLs", { urls: ["http://*", "https://*"] });
  await page("Network.emulateNetworkConditions", { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 });
  console.log((await send("Browser.getVersion")).product);
  let count = 0;
  let runs = 0;
  const failures = [];
  for (const width of [390, 1366]) for (const lang of ["en", "zh-CN"]) {
    await page("Emulation.setDeviceMetricsOverride", { width, height: 850, mobile: width === 390, deviceScaleFactor: 1 });
    for (const tool of allTools) {
      runs++;
      const url = new URL(tool.file + (lang === "en" ? "?lang=en" : ""), here).href;
      const nav = await page("Page.navigate", { url });
      assert(!nav.errorText, nav.errorText);
      let loaded = false;
      for (let retry = 0; retry < 120 && !loaded; retry++) {
        await delay(40);
        const res = await page("Runtime.evaluate", { expression: "document.readyState === 'complete' && location.href === " + JSON.stringify(url) });
        loaded = res.result.value;
      }
      assert(loaded, "Loading " + url);
      errors.length = 0;
      const result = await page("Runtime.evaluate", {
        expression: "(" + replay.toString() + ")(" + JSON.stringify(tool.id) + ", " + JSON.stringify(lang) + ", " + JSON.stringify(allTools.length) + ")",
        awaitPromise: true, returnByValue: true, userGesture: true
      });
      if (errors.length > 0) {
        const errMsg = [width, lang, tool.file, "RUNTIME/NET:", JSON.stringify(errors)].join(" ");
        failures.push(errMsg);
        console.error(errMsg);
        errors.length = 0;
        continue;
      }
      if (result.exceptionDetails) {
        const message = [width, lang, tool.file, result.exceptionDetails.exception?.description].join(" ");
        failures.push(message);
        console.error(message);
        continue;
      }
      count += result.result.value.length;
      console.log(width, lang, tool.file, result.result.value.join(","));
    }
  }

  // Embed + ?tab=... focus pass across all 17 tools at desktop (1366) & mobile (390)
  for (const width of [390, 1366]) {
    await page("Emulation.setDeviceMetricsOverride", { width, height: 850, mobile: width === 390, deviceScaleFactor: 1 });
    for (const tool of allTools) {
      runs++;
      const focusTab = EMBED_FOCUS_TABS[tool.id] || null;
      const qs = focusTab ? `?embed=1&tab=${focusTab.query}` : "?embed=1";
      const url = new URL(tool.file + qs, here).href;
      const nav = await page("Page.navigate", { url });
      assert(!nav.errorText, nav.errorText);
      let loaded = false;
      for (let retry = 0; retry < 120 && !loaded; retry++) {
        await delay(40);
        const res = await page("Runtime.evaluate", { expression: "document.readyState === 'complete' && location.href === " + JSON.stringify(url) });
        loaded = res.result.value;
      }
      assert(loaded, "Loading " + url);
      const result = await page("Runtime.evaluate", {
        expression: "(" + verifyEmbedFocus.toString() + ")(" + JSON.stringify(tool.id) + ", " + JSON.stringify(focusTab) + ")",
        awaitPromise: true, returnByValue: true, userGesture: true
      });
      if (errors.length > 0) {
        const errMsg = [width, "embed", tool.file, "RUNTIME/NET:", JSON.stringify(errors)].join(" ");
        failures.push(errMsg);
        console.error(errMsg);
        errors.length = 0;
        continue;
      }
      if (result.exceptionDetails) {
        const message = [width, "embed", tool.file, result.exceptionDetails.exception?.description].join(" ");
        failures.push(message);
        console.error(message);
        continue;
      }
      count++;
      console.log(width, "embed", tool.file, result.result.value);
    }
  }
  // Retired lab 1-hop redirect shell verification (active in v3_architecture)
  for (const shell of redirectTools) {
    const cases = [
      { label: "default", qs: "?lang=en&embed=1", expectedFile: shell.defaultTargetFile, expectedTab: shell.defaultTab },
      ...Object.entries(shell.tabRoutes).slice(0, 1).map(([tabKey, routeTarget]) => {
        const [routeFile, routeQuery = ""] = String(routeTarget).split("?");
        const routeParams = new URLSearchParams(routeQuery);
        return {
          label: `tab=${tabKey}`,
          qs: `?tab=${encodeURIComponent(tabKey)}&lang=en`,
          expectedFile: basename(routeFile),
          expectedTab: routeParams.get("tab") || tabKey,
        };
      }),
    ];
    await page("Emulation.setDeviceMetricsOverride", { width: 1366, height: 850, mobile: false, deviceScaleFactor: 1 });
    for (const c of cases) {
      runs++;
      errors.length = 0;
      const startUrl = new URL(shell.file + c.qs, here).href;
      const nav = await page("Page.navigate", { url: startUrl });
      assert(!nav.errorText, nav.errorText);
      let finalHref = "";
      for (let retry = 0; retry < 120; retry++) {
        await delay(40);
        const res = await page("Runtime.evaluate", {
          expression: "({ ready: document.readyState, href: location.href, file: location.pathname.split('/').pop() })",
          returnByValue: true,
        });
        const v = res.result?.value;
        if (v && v.ready === "complete" && v.file === c.expectedFile) {
          finalHref = v.href;
          break;
        }
      }
      if (!finalHref) {
        const msg = `redirect ${shell.file}${c.qs} did not reach ${c.expectedFile} in 1 hop`;
        failures.push(msg);
        console.error(msg);
        continue;
      }
      const parsed = new URL(finalHref);
      if (c.expectedTab && parsed.searchParams.get("tab") !== c.expectedTab) {
        const msg = `redirect ${shell.file}${c.qs} landed on ${finalHref} (expected tab=${c.expectedTab})`;
        failures.push(msg);
        console.error(msg);
        continue;
      }
      if (parsed.searchParams.get("lang") !== "en") {
        const msg = `redirect ${shell.file}${c.qs} lost lang=en on ${finalHref}`;
        failures.push(msg);
        console.error(msg);
        continue;
      }
      if (errors.length > 0) {
        const errMsg = ["redirect", shell.file, c.label, "RUNTIME/NET:", JSON.stringify(errors)].join(" ");
        failures.push(errMsg);
        console.error(errMsg);
        errors.length = 0;
        continue;
      }
      count++;
      console.log("redirect", shell.file, c.label, "->", basename(parsed.pathname) + parsed.search);
    }
  }
  assert.deepEqual(failures, []);
  console.log(`PASS: ${runs} muted offline runs (${allTools.length} active tools + ${redirectTools.length} retired redirects, v3=${isV3Active}), ${count} states`);
} finally {
  if (proc.exitCode === null && !proc.signalCode) {
    // Let Chrome drain its renderer processes before releasing the temporary profile.
    proc.stdio[3].end(JSON.stringify({ id: ++id, method: "Browser.close" }) + "\0");
  }
  const timeout = setTimeout(() => proc.kill("SIGTERM"), 20000);
  const force = setTimeout(() => proc.kill("SIGKILL"), 30000);
  await stopped.finally(() => { clearTimeout(timeout); clearTimeout(force); });
  // Slow Chrome helpers may outlive the browser. Address only this isolated process group.
  if (ownGroup && proc.pid) {
    try { process.kill(-proc.pid, "SIGTERM"); }
    catch (error) { if (error.code !== "ESRCH") throw error; }
  }
  for (const stream of proc.stdio) stream?.destroy();
  rmSync(profile, { recursive: true, force: true, maxRetries: 4 });
}
