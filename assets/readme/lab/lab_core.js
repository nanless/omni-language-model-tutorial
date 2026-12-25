/* ==========================================================================
   omni-language-model-tutorial — Shared Micro-Simulator Core Runtime
   - Safe HTML escaping (escHtml) & whitelisted rich inline formatter (fmtRich)
   - Numeric clamping & finite guards (clamp, safeFinite, formatNum)
   - Dark mode sync (?theme=dark, [data-theme="dark"], parent postMessage)
   - ?embed=1 compact iframe mode + ResizeObserver parent height sync
   - Tier A / Tier B badge helper, reset wiring, and shared PCM16 WAV encoder
   ========================================================================== */
(function (root) {
  "use strict";

  var THEME_STORAGE_KEY = "omni_tutorial_theme";
  var themeListeners = [];
  var heightTimer = null;
  var activeLabId = "";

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

  function detectLang(defaultLang) {
    var q = getSearchParams().get("lang");
    if (q === "en" || q === "zh") return q;
    return defaultLang === "en" ? "en" : "zh";
  }

  function isEmbed() {
    var q = getSearchParams().get("embed");
    return q === "1" || q === "true";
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

  /* ---------------- 4. Shared UI Helpers ---------------- */

  function syncSiteLinks(lang) {
    if (typeof document === "undefined") return;
    var isEn = lang === "en";
    var base = isEn ? "../../../site_en/" : "../../../site/";
    var links = document.querySelectorAll("a[data-site-page]");
    for (var i = 0; i < links.length; i++) {
      var a = links[i];
      var page = a.dataset ? a.dataset.sitePage : a.getAttribute("data-site-page");
      if (page) a.setAttribute("href", base + page);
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
    escHtml: escHtml,
    fmtRich: fmtRich,
    clamp: clamp,
    safeFinite: safeFinite,
    formatNum: formatNum,
    detectLang: detectLang,
    isEmbed: isEmbed,
    getTheme: getTheme,
    applyTheme: applyTheme,
    onThemeChange: onThemeChange,
    getCanvasPalette: getCanvasPalette,
    initThemeAndEmbed: initThemeAndEmbed,
    postHeight: postHeight,
    schedulePostHeight: schedulePostHeight,
    syncSiteLinks: syncSiteLinks,
    renderTierBadge: renderTierBadge,
    bindResetButton: bindResetButton,
    encodeWav16Bytes: encodeWav16Bytes
  };
})(typeof window !== "undefined" ? window : globalThis);
