/* ==========================================================================
   omni-language-model-tutorial — Shared Micro-Simulator Core Runtime
   - Safe HTML escaping (escHtml) & whitelisted rich inline formatter (fmtRich)
   - Numeric clamping & finite guards (clamp, safeFinite, formatNum)
   - Dark mode sync (?theme=dark, [data-theme="dark"], parent postMessage)
   - ?embed=1 compact iframe mode + ResizeObserver parent height sync
   - Cross-iframe bidirectional postMessage audio mutex (omni-audio-claim/pause)
   - Tier A / Tier B badge helper, reset wiring, and shared PCM16 WAV encoder
   ========================================================================== */
(function (root) {
  "use strict";

  var THEME_STORAGE_KEY = "omni_tutorial_theme";
  var GITHUB_REPO_URL = "https://github.com/nanless/omni-language-model-tutorial";
  var themeListeners = [];
  var webAudioStoppers = [];
  var audioMutexBound = false;
  var audioClaimSeq = 0;
  var heightTimer = null;
  var activeLabId = "";
  var langObserverStarted = false;

  var LAB_TOOLS = [
    { id: "lab01", group: "lab", file: "lab01_mel_rvq_codec.html", zh: "Lab 1 · Mel 谱与 RVQ/FSQ", en: "Lab 1 · Mel & RVQ/FSQ Codec" },
    { id: "lab02", group: "lab", file: "lab02_delay_pattern_tmrope.html", zh: "Lab 2 · 多流延迟与 3D TMRoPE", en: "Lab 2 · Delay Pattern & 3D TMRoPE" },
    { id: "lab03", group: "lab", file: "lab03_flow_matching_ode.html", zh: "Lab 3 · OT-CFM 流匹配与蒸馏", en: "Lab 3 · OT-CFM Flow & Distillation" },
    { id: "lab04", group: "lab", file: "lab04_duplex_latency_bargein.html", zh: "Lab 4 · 全双工打断与 V2V 延迟", en: "Lab 4 · Full-Duplex Barge-In & V2V" },
    { id: "lab05", group: "lab", file: "lab05_grpo_diffro_alignment.html", zh: "Lab 5 · GRPO/GSPO 与 DiffRO 对齐", en: "Lab 5 · GRPO/GSPO & DiffRO Alignment" },
    { id: "lab06", group: "lab", file: "lab06_quantization_vram_spatial.html", zh: "Lab 6 · 异构量化显存与 FOA 空间", en: "Lab 6 · Quantization, VRAM & FOA" },
    { id: "sim01", group: "sim", file: "sim01_math_sampling_stft_rope.html", zh: "Sim-01 · 采样混叠、STFT 与 RoPE", en: "Sim-01 · Aliasing FFT, STFT & RoPE" },
    { id: "sim02", group: "sim", file: "sim02_frontend_mel_rf.html", zh: "Sim-02 · HTK/Slaney 梅尔与感受野", en: "Sim-02 · HTK/Slaney Mel & Conv RF" },
    { id: "sim04", group: "sim", file: "sim04_ctc_rnnt_lattice.html", zh: "Sim-04 · CTC 与 RNN-T/TDT 格点", en: "Sim-04 · CTC & RNN-T/TDT Lattice" },
    { id: "sim09", group: "sim", file: "sim09_data_mix_replay.html", zh: "Sim-09 · 多域混合、回放与 DPO", en: "Sim-09 · Domain Mix, Replay & DPO" },
    { id: "sim12", group: "sim", file: "sim12_wer_cer_mer_diff.html", zh: "Sim-12 · WER/CER/MER 归一化 Diff", en: "Sim-12 · WER/CER/MER Norm Diff" },
    { id: "sim13", group: "sim", file: "sim13_watermark_privacy.html", zh: "Sim-13 · 水印 BER、McAdams 与合规", en: "Sim-13 · Watermark, McAdams & Law" },
    { id: "sim14", group: "sim", file: "sim14_masked_diffusion_lm.html", zh: "Sim-14 · 掩码扩散解蔽与 σ-VAE", en: "Sim-14 · Masked Diffusion & σ-VAE" },
    { id: "sim16", group: "sim", file: "sim16_av_lipsync_estop.html", zh: "Sim-16 · 音画同步与语音急停", en: "Sim-16 · AV Lip-Sync & Voice E-Stop" },
    { id: "sim17", group: "sim", file: "sim17_audio_reasoning_sarcasm.html", zh: "Sim-17 · 音频反讽推理", en: "Sim-17 · Audio Sarcasm Reasoning" },
    { id: "sim18", group: "sim", file: "sim18_duplex_timeline_microscope.html", zh: "Sim-18 · 全双工 5 架构时间轴显微镜", en: "Sim-18 · Full-Duplex 5-Arch Timeline Microscope" },
    { id: "sim19", group: "sim", file: "sim19_serving_rl_step_sandbox.html", zh: "Sim-19 · 200 ms Serving & GRPO 沙盒", en: "Sim-19 · 200 ms Serving & GRPO Sandbox" }
  ];

  /* ---------------- 1. Safe Escaping & Formatting ---------------- */

  function escHtml(value) {
    return String(value === null || value === undefined ? "" : value).replace(/[&<>"']/g, function (ch) {
      if (ch === "&") return "&amp;";
      if (ch === "<") return "&lt;";
      if (ch === ">") return "&gt;";
      if (ch === '"') return "&quot;";
      return "&#39;";
    });
  }

  function fmtRich(value) {
    var tokens = [];
    var hold = function (html) {
      var key = "\u0000L" + tokens.length + "\u0000";
      tokens.push(html);
      return key;
    };
    var out = String(value === null || value === undefined ? "" : value)
      .replace(/`([^`]+)`/g, function (_m, code) {
        return hold("<code>" + escHtml(code) + "</code>");
      });
    out = escHtml(out).replace(/\*\*((?:[^*]|\*(?!\*))+)\*\*/g, "<strong>$1</strong>");
    while (/\u0000L\d+\u0000/.test(out)) {
      out = out.replace(/\u0000L(\d+)\u0000/g, function (_m, idx) {
        return tokens[Number(idx)];
      });
    }
    return out;
  }

  /* ---------------- 2. Numeric Clamping & Finite Guards ---------------- */

  function safeFinite(val, fallback) {
    var fb = typeof fallback === "number" && Number.isFinite(fallback) ? fallback : 0;
    var n = Number(val);
    return Number.isFinite(n) ? n : fb;
  }

  function clamp(val, lo, hi, fallback) {
    var minV = safeFinite(lo, 0);
    var maxV = safeFinite(hi, minV);
    if (maxV < minV) {
      var tmp = minV;
      minV = maxV;
      maxV = tmp;
    }
    var n = Number(val);
    if (!Number.isFinite(n)) {
      return fallback !== undefined ? clamp(fallback, minV, maxV, minV) : minV;
    }
    return Math.max(minV, Math.min(maxV, n));
  }

  function formatNum(val, digits, unit) {
    var d = Math.max(0, Math.min(8, Math.floor(safeFinite(digits, 1))));
    var suffix = unit ? " " + unit : "";
    if (val === Infinity) return "∞" + suffix;
    if (val === -Infinity) return "-∞" + suffix;
    var n = Number(val);
    if (!Number.isFinite(n)) return "—";
    return n.toFixed(d) + suffix;
  }

  /* ---------------- 3. Query Params, Theme & Embed Sync ---------------- */

  function getSearchParams() {
    try {
      return new URLSearchParams(root.location ? root.location.search : "");
    } catch (_e) {
      return new URLSearchParams("");
    }
  }

  function normalizeLangTag(raw) {
    var s = String(raw === null || raw === undefined ? "" : raw).trim().toLowerCase();
    if (s === "en" || s.indexOf("en-") === 0 || s.indexOf("en_") === 0) return "en";
    if (s === "zh" || s.indexOf("zh-") === 0 || s.indexOf("zh_") === 0) return "zh";
    return "";
  }

  function detectLang(defaultLang) {
    var norm = normalizeLangTag(getSearchParams().get("lang"));
    if (norm) return norm;
    return normalizeLangTag(defaultLang) === "en" ? "en" : "zh";
  }

  function isEmbed() {
    var q = getSearchParams().get("embed");
    return q === "1" || q === "true";
  }

  function getRequestedTab(validTabs, aliases, fallbackTab) {
    var raw = String(getSearchParams().get("tab") || "").trim().toLowerCase();
    var validList = Array.isArray(validTabs) ? validTabs : [];
    var aliasMap = (aliases && typeof aliases === "object") ? aliases : {};
    var mapped = raw && Object.prototype.hasOwnProperty.call(aliasMap, raw) ? String(aliasMap[raw]).toLowerCase() : raw;
    if (mapped && validList.indexOf(mapped) !== -1) {
      if (typeof document !== "undefined" && document.documentElement) {
        if (document.documentElement.classList) {
          document.documentElement.classList.add("lab-tab-focused");
        } else {
          var cls = document.documentElement.getAttribute("class") || "";
          if (cls.indexOf("lab-tab-focused") === -1) {
            document.documentElement.setAttribute("class", (cls + " lab-tab-focused").trim());
          }
        }
      }
      return mapped;
    }
    return fallbackTab !== undefined ? fallbackTab : (validList[0] || "");
  }

  function getTheme() {
    if (typeof document !== "undefined" && document.documentElement) {
      if (document.documentElement.dataset && document.documentElement.dataset.theme === "dark") {
        return "dark";
      }
      if (document.documentElement.getAttribute && document.documentElement.getAttribute("data-theme") === "dark") {
        return "dark";
      }
    }
    return "light";
  }

  function applyTheme(theme, persist) {
    var t = theme === "dark" ? "dark" : "light";
    if (typeof document !== "undefined" && document.documentElement) {
      if (document.documentElement.dataset) {
        document.documentElement.dataset.theme = t;
      } else if (document.documentElement.setAttribute) {
        document.documentElement.setAttribute("data-theme", t);
      }
    }
    if (persist) {
      try {
        if (root.localStorage) root.localStorage.setItem(THEME_STORAGE_KEY, t);
      } catch (_e) {}
    }
    for (var i = 0; i < themeListeners.length; i++) {
      try { themeListeners[i](t); } catch (_e) {}
    }
    return t;
  }

  function onThemeChange(fn) {
    if (typeof fn === "function") themeListeners.push(fn);
  }

  function getCanvasPalette() {
    if (getTheme() === "dark") {
      return {
        bg: "#161C24",
        plotBg: "#12171E",
        grid: "#2A3442",
        border: "#526072",
        ink: "#EAE6DC",
        muted: "#95A3B3",
        onAccent: "#101419",
        teal: "#45B8C4",
        tealSoft: "rgba(69, 184, 196, 0.35)",
        red: "#F2766B",
        redSoft: "rgba(242, 118, 107, 0.32)",
        amber: "#F0A64A",
        green: "#4BC48A",
        indigo: "#A998EB",
        pillBg: "#1D2530",
        pillBorder: "#404D5E",
        pillText: "#EAE6DC"
      };
    }
    return {
      bg: "#FAF8F2",
      plotBg: "#FFFFFF",
      grid: "#E0DAD0",
      border: "#262A30",
      ink: "#14191F",
      muted: "#525D69",
      onAccent: "#FFFFFF",
      teal: "#0F6A73",
      tealSoft: "#93C2C7",
      red: "#B42318",
      redSoft: "#E6A8A2",
      amber: "#B45309",
      green: "#1F6F4A",
      indigo: "#5B4B9A",
      pillBg: "#FAF8F2",
      pillBorder: "#D5CEC0",
      pillText: "#5A3D28"
    };
  }

  function postHeight(labId) {
    if (typeof document === "undefined" || !root.parent || root.parent === root) return;
    try {
      var body = document.body;
      var docEl = document.documentElement;
      var h = Math.max(
        body ? (body.scrollHeight || 0) : 0,
        docEl ? (docEl.scrollHeight || 0) : 0
      );
      if (h > 0 && Number.isFinite(h)) {
        root.parent.postMessage({
          type: "omni-lab-height",
          labId: labId || activeLabId || "",
          height: Math.ceil(h)
        }, "*");
      }
    } catch (_e) {}
  }

  function schedulePostHeight() {
    clearTimeout(heightTimer);
    heightTimer = setTimeout(function () {
      postHeight(activeLabId);
    }, 60);
  }

  function initThemeAndEmbed(opts) {
    var options = opts || {};
    activeLabId = String(options.labId || "");
    var params = getSearchParams();
    var embed = isEmbed();

    if (embed && typeof document !== "undefined" && document.documentElement) {
      if (document.documentElement.classList) {
        document.documentElement.classList.add("lab-embed");
      } else {
        var cls = document.documentElement.getAttribute("class") || "";
        if (cls.indexOf("lab-embed") === -1) {
          document.documentElement.setAttribute("class", (cls + " lab-embed").trim());
        }
      }
    }

    var qTheme = params.get("theme");
    var initialTheme = "light";
    if (qTheme === "dark" || qTheme === "light") {
      initialTheme = qTheme;
    } else if (typeof document !== "undefined" && document.documentElement && document.documentElement.dataset && document.documentElement.dataset.theme) {
      initialTheme = document.documentElement.dataset.theme;
    } else {
      try {
        if (root.localStorage) {
          var saved = root.localStorage.getItem(THEME_STORAGE_KEY);
          if (saved === "dark" || saved === "light") initialTheme = saved;
        }
      } catch (_e) {}
    }
    applyTheme(initialTheme, false);

    if (typeof root.addEventListener === "function") {
      root.addEventListener("message", function (ev) {
        if (!ev || !ev.data || typeof ev.data !== "object") return;
        if (ev.data.type === "omni-theme" && (ev.data.theme === "dark" || ev.data.theme === "light")) {
          applyTheme(ev.data.theme, false);
        } else if (ev.data.type === "omni-request-height") {
          postHeight(activeLabId);
        }
      });

      if (embed) {
        root.addEventListener("resize", schedulePostHeight);
        if (typeof root.ResizeObserver === "function" && typeof document !== "undefined" && document.body) {
          try {
            var ro = new root.ResizeObserver(schedulePostHeight);
            ro.observe(document.body);
          } catch (_e) {}
        }
        schedulePostHeight();
      }
    }

    return { embed: embed, theme: getTheme() };
  }

  /* ---------------- 3b. Cross-Iframe Bidirectional Audio Mutex ---------------- */

  function getActiveTools() {
    var src = Array.isArray(root.OMNI_LAB_TOOLS) && root.OMNI_LAB_TOOLS.length > 0
      ? root.OMNI_LAB_TOOLS
      : LAB_TOOLS;
    var out = [];
    for (var i = 0; i < src.length; i++) {
      var item = src[i];
      if (item && !item.retired) out.push(item);
    }
    return out;
  }

  function registerWebAudioStopper(fn) {
    if (typeof fn !== "function") {
      return function () {};
    }
    if (webAudioStoppers.indexOf(fn) === -1) {
      webAudioStoppers.push(fn);
    }
    return function unregisterWebAudioStopper() {
      var idx = webAudioStoppers.indexOf(fn);
      if (idx !== -1) webAudioStoppers.splice(idx, 1);
    };
  }

  function pauseLocalAudioElements(exceptAudio) {
    if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") return;
    var players = document.querySelectorAll("audio");
    for (var i = 0; i < players.length; i++) {
      var player = players[i];
      if (!player || player === exceptAudio) continue;
      if (!player.paused && typeof player.pause === "function") {
        try { player.pause(); } catch (_e) {}
      }
    }
  }

  function pauseAllAudio(opts) {
    var info = opts && typeof opts === "object" ? opts : {};
    pauseLocalAudioElements(info.exceptAudio || null);
    var stoppers = webAudioStoppers.slice();
    for (var i = 0; i < stoppers.length; i++) {
      try { stoppers[i](info); } catch (_e) {}
    }
  }

  function claimAudio(opts) {
    var info = opts && typeof opts === "object" ? opts : {};
    var sourceId = String(info.sourceId || activeLabId || currentToolFile() || "lab");
    var token = String(info.token || (sourceId + "-" + (++audioClaimSeq)));
    if (info.exceptAudio) {
      pauseLocalAudioElements(info.exceptAudio);
    }
    if (root.parent && root.parent !== root && typeof root.parent.postMessage === "function") {
      try {
        root.parent.postMessage({
          type: "omni-audio-claim",
          sourceId: sourceId,
          token: token
        }, "*");
      } catch (_e) {}
    }
    return token;
  }

  function bindAudioMutex() {
    if (audioMutexBound) return;
    audioMutexBound = true;

    if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
      document.addEventListener("play", function (ev) {
        var target = ev && ev.target;
        if (!target || String(target.tagName || "").toUpperCase() !== "AUDIO") return;
        claimAudio({ exceptAudio: target });
      }, true);
    }

    if (typeof root.addEventListener === "function") {
      root.addEventListener("message", function (ev) {
        if (!ev || !ev.data || typeof ev.data !== "object") return;
        if (ev.data.type === "omni-audio-pause") {
          pauseAllAudio({
            reason: String(ev.data.reason || "parent-pause"),
            sourceId: ev.data.sourceId || "",
            token: ev.data.token || ""
          });
        }
      });
    }
  }

  bindAudioMutex();

  /* ---------------- 4. Shared UI Helpers & Tool Switcher ---------------- */

  function currentEffectiveLang(explicitLang) {
    var exp = normalizeLangTag(explicitLang);
    if (exp) return exp;
    if (typeof document !== "undefined" && document.documentElement) {
      var docLang = document.documentElement.lang || (document.documentElement.getAttribute ? document.documentElement.getAttribute("lang") : "") || "";
      var docNorm = normalizeLangTag(docLang);
      if (docNorm) return docNorm;
    }
    return detectLang("zh");
  }

  function currentToolFile() {
    var pathname = (root.location && root.location.pathname) ? String(root.location.pathname) : "";
    var base = pathname.split("/").pop() || "";
    var tools = getActiveTools();
    for (var i = 0; i < tools.length; i++) {
      if (tools[i].file === base) return base;
    }
    for (var j = 0; j < LAB_TOOLS.length; j++) {
      if (LAB_TOOLS[j].file === base) return base;
    }
    return "";
  }

  function buildToolUrl(targetFile, lang, theme) {
    var qs = new URLSearchParams();
    var effLang = currentEffectiveLang(lang);
    var curParams = getSearchParams();
    var curLang = normalizeLangTag(curParams.get("lang"));
    if (effLang === "en") {
      qs.set("lang", "en");
    } else if (curLang === "zh") {
      qs.set("lang", "zh");
    }
    var effTheme = (theme === "dark" || theme === "light") ? theme : getTheme();
    if (effTheme === "dark") {
      qs.set("theme", "dark");
    } else if (curParams.get("theme") === "light") {
      qs.set("theme", "light");
    }
    var query = qs.toString();
    return query ? targetFile + "?" + query : targetFile;
  }

  function syncAriaLabels(lang, dictOrMap) {
    if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") return;
    var effLang = currentEffectiveLang(lang);
    var isEn = effLang === "en";

    // 1. Declarative data-aria-zh / data-aria-en attributes
    var pairNodes = document.querySelectorAll("[data-aria-en], [data-aria-zh]");
    for (var i = 0; i < pairNodes.length; i++) {
      var node = pairNodes[i];
      var val = isEn
        ? (node.getAttribute ? node.getAttribute("data-aria-en") : (node.dataset && node.dataset.ariaEn))
        : (node.getAttribute ? node.getAttribute("data-aria-zh") : (node.dataset && node.dataset.ariaZh));
      if (val) node.setAttribute("aria-label", val);
    }

    // 2. Keyed data-i18n-aria="dictKey" when dict is provided
    if (dictOrMap && typeof dictOrMap === "object" && !Array.isArray(dictOrMap)) {
      var keyNodes = document.querySelectorAll("[data-i18n-aria]");
      for (var j = 0; j < keyNodes.length; j++) {
        var kn = keyNodes[j];
        var key = kn.getAttribute ? kn.getAttribute("data-i18n-aria") : (kn.dataset && kn.dataset.i18nAria);
        if (key && Object.prototype.hasOwnProperty.call(dictOrMap, key) && dictOrMap[key]) {
          kn.setAttribute("aria-label", String(dictOrMap[key]));
        }
      }
      // Also support explicit { elementId: label } map
      var mapKeys = Object.keys(dictOrMap);
      for (var k = 0; k < mapKeys.length; k++) {
        var idKey = mapKeys[k];
        var target = document.getElementById ? document.getElementById(idKey) : null;
        if (target && typeof dictOrMap[idKey] === "string" && dictOrMap[idKey]) {
          target.setAttribute("aria-label", dictOrMap[idKey]);
        }
      }
    } else if (Array.isArray(dictOrMap)) {
      // 3. Explicit [["id", label], ...] pairs
      for (var m = 0; m < dictOrMap.length; m++) {
        var pair = dictOrMap[m];
        if (!Array.isArray(pair) || pair.length < 2) continue;
        var el = document.getElementById ? document.getElementById(pair[0]) : null;
        if (el && pair[1]) el.setAttribute("aria-label", String(pair[1]));
      }
    }
  }

  function simRangeLabel(tools) {
    var maxNum = 19;
    for (var i = 0; i < tools.length; i++) {
      var m = /^sim(\d+)$/i.exec(String(tools[i].id || ""));
      if (m) {
        var n = Number(m[1]);
        if (Number.isFinite(n) && n > maxNum) maxNum = n;
      }
    }
    return "Sim-01–" + String(maxNum);
  }

  function syncSwitcherLang(lang) {
    if (typeof document === "undefined" || typeof document.getElementById !== "function") return;
    var effLang = currentEffectiveLang(lang);
    var isEn = effLang === "en";
    var tools = getActiveTools();
    var toolCount = tools.length;
    var simRange = simRangeLabel(tools);
    var overview = document.getElementById("labOverviewLink");
    if (overview) {
      overview.textContent = isEn ? ("All " + toolCount + " Labs") : "实验室总览";
      overview.setAttribute("data-site-page", "labs.html");
      overview.setAttribute("href", (isEn ? "../../../site_en/" : "../../../site/") + "labs.html");
      overview.setAttribute("aria-label", isEn ? ("Back to all " + toolCount + " interactive labs overview") : ("返回 " + toolCount + " 套交互实验室总览"));
    }
    var github = document.getElementById("labGithubLink");
    if (github) {
      github.setAttribute("aria-label", isEn ? "Open GitHub repository (opens in a new tab)" : "打开 GitHub 开源仓库（新标签页）");
    }
    var sel = document.getElementById("labToolSwitcher");
    if (sel) {
      sel.setAttribute("aria-label", isEn ? ("Switch across all " + toolCount + " interactive labs and micro-simulators") : ("切换 " + toolCount + " 套交互实验室与微模拟器"));
      var grpLab = document.getElementById("labSwitcherOptLab");
      if (grpLab) grpLab.setAttribute("label", isEn ? "Core Labs (Lab 1–6)" : "Lab 1–6 核心实验室");
      var grpSim = document.getElementById("labSwitcherOptSim");
      if (grpSim) grpSim.setAttribute("label", isEn ? ("Micro-Simulators (" + simRange + ")") : (simRange + " 专题微模拟器"));
      if (typeof document.querySelectorAll === "function") {
        var opts = document.querySelectorAll("#labToolSwitcher option[data-tool-id]");
        for (var i = 0; i < opts.length; i++) {
          var opt = opts[i];
          var tid = opt.getAttribute ? opt.getAttribute("data-tool-id") : (opt.dataset && opt.dataset.toolId);
          for (var j = 0; j < tools.length; j++) {
            if (tools[j].id === tid) {
              opt.textContent = isEn ? tools[j].en : tools[j].zh;
              break;
            }
          }
        }
      }
    }
  }

  function startLangObserver() {
    if (langObserverStarted) return;
    if (typeof document === "undefined" || !document.documentElement) return;
    if (typeof root.MutationObserver !== "function") return;
    langObserverStarted = true;
    try {
      var obs = new root.MutationObserver(function (mutations) {
        for (var i = 0; i < mutations.length; i++) {
          if (mutations[i].attributeName === "lang") {
            var eff = currentEffectiveLang();
            syncSwitcherLang(eff);
            syncAriaLabels(eff);
            break;
          }
        }
      });
      obs.observe(document.documentElement, { attributes: true, attributeFilter: ["lang"] });
    } catch (_e) {}
  }

  function mountLabSwitcher(lang) {
    if (isEmbed()) return null;
    if (typeof document === "undefined" || typeof document.querySelector !== "function" || typeof document.createElement !== "function") {
      return null;
    }
    var nav = document.querySelector(".top-nav");
    if (!nav) return null;

    var existing = document.getElementById ? document.getElementById("labSwitcherGroup") : null;
    if (existing) {
      syncSwitcherLang(lang);
      syncAriaLabels(lang);
      startLangObserver();
      return existing;
    }

    var effLang = currentEffectiveLang(lang);
    var isEn = effLang === "en";
    var curFile = currentToolFile();
    var tools = getActiveTools();
    var toolCount = tools.length;
    var simRange = simRangeLabel(tools);

    var wrap = document.createElement("div");
    wrap.id = "labSwitcherGroup";
    wrap.className = "top-nav-group lab-switcher-group lab-embed-nav-hide";

    var overview = document.createElement("a");
    overview.id = "labOverviewLink";
    overview.className = "lab-overview-link";
    overview.setAttribute("data-site-page", "labs.html");
    overview.setAttribute("href", (isEn ? "../../../site_en/" : "../../../site/") + "labs.html");
    overview.setAttribute("aria-label", isEn ? ("Back to all " + toolCount + " interactive labs overview") : ("返回 " + toolCount + " 套交互实验室总览"));
    overview.textContent = isEn ? ("All " + toolCount + " Labs") : "实验室总览";
    wrap.appendChild(overview);

    var sel = document.createElement("select");
    sel.id = "labToolSwitcher";
    sel.className = "lab-switcher-select";
    sel.setAttribute("aria-label", isEn ? ("Switch across all " + toolCount + " interactive labs and micro-simulators") : ("切换 " + toolCount + " 套交互实验室与微模拟器"));

    var grpLab = document.createElement("optgroup");
    grpLab.id = "labSwitcherOptLab";
    grpLab.setAttribute("label", isEn ? "Core Labs (Lab 1–6)" : "Lab 1–6 核心实验室");

    var grpSim = document.createElement("optgroup");
    grpSim.id = "labSwitcherOptSim";
    grpSim.setAttribute("label", isEn ? ("Micro-Simulators (" + simRange + ")") : (simRange + " 专题微模拟器"));

    for (var i = 0; i < tools.length; i++) {
      var item = tools[i];
      var opt = document.createElement("option");
      opt.value = item.file;
      opt.setAttribute("value", item.file);
      opt.setAttribute("data-tool-id", item.id);
      opt.textContent = isEn ? item.en : item.zh;
      if (item.file === curFile) {
        opt.selected = true;
        opt.setAttribute("selected", "selected");
      }
      if (item.group === "lab") grpLab.appendChild(opt);
      else grpSim.appendChild(opt);
    }
    sel.appendChild(grpLab);
    sel.appendChild(grpSim);
    if (curFile) sel.value = curFile;

    sel.addEventListener("change", function () {
      var targetFile = sel.value;
      if (!targetFile || targetFile === currentToolFile()) return;
      var dest = buildToolUrl(targetFile);
      if (root.location) root.location.href = dest;
    });

    wrap.appendChild(sel);

    var github = document.createElement("a");
    github.id = "labGithubLink";
    github.className = "lab-overview-link lab-github-link lab-embed-nav-hide";
    github.setAttribute("href", GITHUB_REPO_URL);
    github.setAttribute("target", "_blank");
    github.setAttribute("rel", "noopener noreferrer");
    github.setAttribute("aria-label", isEn ? "Open GitHub repository (opens in a new tab)" : "打开 GitHub 开源仓库（新标签页）");
    github.textContent = "GitHub ↗";
    wrap.appendChild(github);

    // Insert before the rightmost control group if there are >= 2 children, else append
    var children = nav.children || [];
    if (children.length >= 2 && typeof nav.insertBefore === "function") {
      nav.insertBefore(wrap, children[children.length - 1]);
    } else if (typeof nav.appendChild === "function") {
      nav.appendChild(wrap);
    }

    startLangObserver();
    syncAriaLabels(effLang);
    return wrap;
  }

  function syncSiteLinks(lang) {
    if (typeof document === "undefined") return;
    var effLang = currentEffectiveLang(lang);
    var isEn = effLang === "en";
    var base = isEn ? "../../../site_en/" : "../../../site/";
    var links = document.querySelectorAll("a[data-site-page]");
    for (var i = 0; i < links.length; i++) {
      var a = links[i];
      var page = a.dataset ? a.dataset.sitePage : a.getAttribute("data-site-page");
      if (page) a.setAttribute("href", base + page);
    }
    syncSwitcherLang(effLang);
    syncAriaLabels(effLang);
  }

  if (typeof document !== "undefined") {
    var autoMount = function () {
      var initLang = detectLang("zh");
      mountLabSwitcher(initLang);
      syncSwitcherLang(initLang);
      syncAriaLabels(initLang);
    };
    if (document.readyState === "loading" && typeof document.addEventListener === "function") {
      document.addEventListener("DOMContentLoaded", autoMount);
    } else {
      autoMount();
    }
  }

  function renderTierBadge(el, tier, lang) {
    if (!el) return;
    var isA = String(tier).toUpperCase() === "A";
    var isEn = lang === "en";
    el.className = "lab-tier-badge " + (isA ? "lab-tier-badge--a" : "lab-tier-badge--b");
    if (isA) {
      el.textContent = isEn
        ? "[Tier A · Real Math/Physics Kernel · Verified Against Python Core]"
        : "[Tier A · 真实物理/数学核 · 已与 Python 代码核对拍]";
    } else {
      el.textContent = isEn
        ? "[Tier B · Phenomenological System Model]"
        : "[Tier B · 现象级教学系统模型]";
    }
  }

  function bindResetButton(btnEl, resetFn) {
    if (!btnEl || typeof resetFn !== "function") return;
    btnEl.setAttribute("type", "button");
    btnEl.addEventListener("click", function () {
      resetFn();
      schedulePostHeight();
    });
  }

  /* ---------------- 5. Shared PCM16 WAV Encoder ---------------- */

  function encodeWav16Bytes(samples, sampleRate) {
    var fs = Math.round(clamp(sampleRate || 16000, 8000, 96000, 16000));
    var n = samples.length;
    var bytes = new Uint8Array(44 + n * 2);
    var v = new DataView(bytes.buffer);
    var writeStr = function (off, str) {
      for (var i = 0; i < str.length; i++) v.setUint8(off + i, str.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    v.setUint32(4, 36 + n * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    v.setUint32(16, 16, true);
    v.setUint16(20, 1, true);
    v.setUint16(22, 1, true);
    v.setUint32(24, fs, true);
    v.setUint32(28, fs * 2, true);
    v.setUint16(32, 2, true);
    v.setUint16(34, 16, true);
    writeStr(36, "data");
    v.setUint32(40, n * 2, true);
    for (var i = 0; i < n; i++) {
      var clamped = clamp(samples[i], -0.98, 0.98, 0);
      v.setInt16(44 + i * 2, Math.round(clamped * 32767), true);
    }
    return bytes;
  }

  root.LabCore = {
    LAB_TOOLS: LAB_TOOLS,
    getActiveTools: getActiveTools,
    GITHUB_REPO_URL: GITHUB_REPO_URL,
    escHtml: escHtml,
    fmtRich: fmtRich,
    clamp: clamp,
    safeFinite: safeFinite,
    formatNum: formatNum,
    detectLang: detectLang,
    isEmbed: isEmbed,
    getRequestedTab: getRequestedTab,
    getTheme: getTheme,
    applyTheme: applyTheme,
    onThemeChange: onThemeChange,
    getCanvasPalette: getCanvasPalette,
    initThemeAndEmbed: initThemeAndEmbed,
    postHeight: postHeight,
    schedulePostHeight: schedulePostHeight,
    registerWebAudioStopper: registerWebAudioStopper,
    claimAudio: claimAudio,
    pauseAllAudio: pauseAllAudio,
    buildToolUrl: buildToolUrl,
    mountLabSwitcher: mountLabSwitcher,
    syncSwitcherLang: syncSwitcherLang,
    syncAriaLabels: syncAriaLabels,
    syncSiteLinks: syncSiteLinks,
    renderTierBadge: renderTierBadge,
    bindResetButton: bindResetButton,
    encodeWav16Bytes: encodeWav16Bytes
  };
})(typeof window !== "undefined" ? window : globalThis);
