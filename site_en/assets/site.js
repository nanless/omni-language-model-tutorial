/* ==========================================================================
   omni-language-model-tutorial — Core Course Site Runtime
   - Strict escHtml() / fmtRich() isolation (never swallows <BOS>/<0>/<1>)
   - Dark mode & Beginner/Full mode toggles (localStorage persisted)
   - All-path ensureArchiveOpenForTarget(el) + MathJax relayout
   - Interactive Canvas Waveform Audio Player (60fps rAF, readyState=0 seek,
     global mutex, 0.75x/1x/1.25x speed, Left/Right seek, file:// notice)
   - Inline Glossary & Symbol Hover/Click Tooltip
   - Click-to-Activate Micro-Simulator (?embed=1) + On-This-Page TOC ScrollSpy
   ========================================================================== */
(function (root) {
  "use strict";

  var IS_EN = /^en/i.test(document.documentElement.lang || "");
  var THEME_KEY = "omni_tutorial_theme";
  var BEGINNER_KEY = "omni_tutorial_beginner";

  /* ---------------- 1. Safe Escaping & Rich Formatting ---------------- */

  function escHtml(s) {
    return String(s === null || s === undefined ? "" : s).replace(/[&<>"']/g, function (c) {
      return c === "&" ? "&amp;" : c === "<" ? "&lt;" : c === ">" ? "&gt;" : c === '"' ? "&quot;" : "&#39;";
    });
  }

  function isSafeHref(raw) {
    if (typeof raw !== "string") return false;
    var u = raw.trim();
    if (!u || /[\x00-\x1f\x7f]/.test(u)) return false;
    if (/^(?:https?:\/\/|#|\/|\.\.?\/|[A-Za-z0-9._-]+\/|[A-Za-z0-9._-]+\.(?:html|md|pdf|wav|png|svg))/i.test(u)) {
      return !/^(?:javascript|data|vbscript):/i.test(u);
    }
    return false;
  }

  function fmtRich(s) {
    var tokens = [];
    var hold = function (html) {
      var k = "\u0000R" + tokens.length + "\u0000";
      tokens.push(html);
      return k;
    };
    var out = String(s === null || s === undefined ? "" : s)
      .replace(/``((?:[^`]|`(?!`))+?)``/g, function (_m, code) {
        return hold("<code>" + escHtml(code.trim()) + "</code>");
      })
      .replace(/`([^`]+)`/g, function (_m, code) {
        return hold("<code>" + escHtml(code) + "</code>");
      })
      .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, function (_m, label, url) {
        if (!isSafeHref(url)) return escHtml(label);
        return hold('<a href="' + escHtml(url) + '">' + escHtml(label) + "</a>");
      });

    out = escHtml(out)
      .replace(/\*\*((?:[^*]|\*(?!\*))+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[\s(（【「])\*([^*\n]+?)\*(?=[\s.,;:!?)）】」，。；：]|$)/g, "$1<em>$2</em>");

    while (/\u0000R\d+\u0000/.test(out)) {
      out = out.replace(/\u0000R(\d+)\u0000/g, function (_m, idx) {
        return tokens[Number(idx)];
      });
    }
    return out;
  }

  /* ---------------- Toast ---------------- */

  var toastEl = null;
  var toastTimer = null;
  function showToast(msg) {
    if (!toastEl) {
      toastEl = document.createElement("div");
      toastEl.className = "omni-toast";
      toastEl.setAttribute("role", "status");
      toastEl.setAttribute("aria-live", "polite");
      document.body.appendChild(toastEl);
    }
    toastEl.textContent = String(msg || "");
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      toastEl.classList.remove("show");
    }, 2200);
  }

  /* ---------------- Path Helpers ---------------- */

  function getMeta(name, fallback) {
    var m = document.querySelector('meta[name="' + name + '"]');
    return m ? (m.getAttribute("content") || fallback) : fallback;
  }

  function getSiteRootPrefix() {
    var meta = getMeta("omni-site-root", "");
    if (meta) return meta;
    var scripts = document.getElementsByTagName("script");
    for (var i = scripts.length - 1; i >= 0; i--) {
      var src = scripts[i].getAttribute("src") || "";
      var m = src.match(/^(.*)assets\/site\.js(?:[?#]|$)/);
      if (m) return m[1];
    }
    return "";
  }

  function getRepoRootPrefix() {
    var meta = getMeta("omni-repo-root", "");
    if (meta) return meta;
    return getSiteRootPrefix() + "../";
  }

  /* ---------------- 2. Theme, Beginner Mode & Proof Toggle ---------------- */

  function applyTheme(theme, persist) {
    var t = theme === "dark" ? "dark" : "light";
    document.documentElement.dataset.theme = t;
    if (persist) {
      try { localStorage.setItem(THEME_KEY, t); } catch (_e) {}
    }
    document.querySelectorAll("[data-toggle-theme]").forEach(function (btn) {
      var isDark = t === "dark";
      btn.setAttribute("aria-pressed", String(isDark));
      btn.textContent = IS_EN ? (isDark ? "Light" : "Dark") : (isDark ? "浅色" : "暗黑");
    });
    document.querySelectorAll(".sim-embed-iframe").forEach(function (iframe) {
      try {
        if (iframe.contentWindow) {
          iframe.contentWindow.postMessage({ type: "omni-theme", theme: t }, "*");
        }
      } catch (_e) {}
    });
    redrawAllWaveforms();
  }

  function applyBeginnerMode(enabled, persist) {
    var on = Boolean(enabled);
    document.documentElement.classList.toggle("beginner-mode", on);
    if (persist) {
      try { localStorage.setItem(BEGINNER_KEY, on ? "1" : "0"); } catch (_e) {}
    }
    document.querySelectorAll("[data-toggle-beginner]").forEach(function (btn) {
      btn.setAttribute("aria-pressed", String(on));
      btn.textContent = IS_EN
        ? (on ? "Full Mode" : "Beginner")
        : (on ? "完整推导" : "新手模式");
    });
    if (on) {
      document.querySelectorAll("details.details-proof, details.details-reading, details.details-script").forEach(function (d) {
        d.open = false;
      });
    }
  }

  function togglePageProofs(btn) {
    var list = document.querySelectorAll("details.details-proof, details.tutorial-disclosure");
    if (!list.length) {
      showToast(IS_EN ? "No collapsible derivations on this page" : "本页没有可折叠的推导或解答块");
      return;
    }
    var anyClosed = false;
    for (var i = 0; i < list.length; i++) {
      if (!list[i].open) { anyClosed = true; break; }
    }
    var targetOpen = anyClosed;
    if (targetOpen && document.documentElement.classList.contains("beginner-mode")) {
      applyBeginnerMode(false, true);
    }
    list.forEach(function (d) { d.open = targetOpen; });
    if (btn) {
      btn.setAttribute("aria-expanded", String(targetOpen));
      btn.textContent = IS_EN
        ? (targetOpen ? "Collapse derivations" : "Expand derivations")
        : (targetOpen ? "收起本页推导" : "展开本页推导");
    }
    reflowMath();
    showToast(IS_EN
      ? (targetOpen ? "Expanded all disclosures on this page" : "Collapsed all disclosures on this page")
      : (targetOpen ? "已展开本页全部推导与折叠块" : "已收起本页全部推导与折叠块"));
  }

  /* ---------------- 3. All-Path ensureArchiveOpenForTarget + MathJax Reflow ---------------- */

  var mathReflowChain = Promise.resolve();
  var mathPendingScopes = [];
  var mathPendingFull = false;
  var mathReflowRaf = 0;
  var mathStartupSettled = false;
  var mathStartupWatched = false;

  function runFitWideDisplayMath() {
    if (typeof window.fitWideDisplayMath === "function") {
      try { window.fitWideDisplayMath(); } catch (_e) {}
    }
  }

  function hasUnrenderedMath(scopeEl) {
    if (!scopeEl || scopeEl.isConnected === false) return false;
    var walker = document.createTreeWalker(scopeEl, NodeFilter.SHOW_TEXT);
    var node;
    while ((node = walker.nextNode())) {
      var parent = node.parentElement;
      if (!parent || parent.closest("pre, code, script, style, textarea, mjx-container")) continue;
      var txt = node.nodeValue || "";
      if (txt.indexOf("$") !== -1 || txt.indexOf("\\(") !== -1 || txt.indexOf("\\[") !== -1) {
        return true;
      }
    }
    return false;
  }

  function dedupeConnectedScopes(scopes) {
    var live = [];
    for (var i = 0; i < scopes.length; i++) {
      var el = scopes[i];
      if (el && el.isConnected !== false && live.indexOf(el) === -1) {
        live.push(el);
      }
    }
    var roots = [];
    for (var j = 0; j < live.length; j++) {
      var cand = live[j];
      var nested = false;
      for (var k = 0; k < live.length; k++) {
        if (k !== j && live[k].contains(cand)) {
          nested = true;
          break;
        }
      }
      if (!nested) roots.push(cand);
    }
    return roots;
  }

  function watchMathStartup() {
    var mjx = window.MathJax;
    if (!mjx || !mjx.startup || !mjx.startup.promise || typeof mjx.startup.promise.then !== "function") {
      return null;
    }
    if (!mathStartupWatched) {
      mathStartupWatched = true;
      var onSettled = function () {
        mathStartupSettled = true;
        if (mathPendingFull || mathPendingScopes.length) {
          scheduleMathReflowFlush();
        }
      };
      mjx.startup.promise.then(onSettled, onSettled);
    }
    return mjx.startup.promise;
  }

  function flushMathReflow() {
    mathReflowRaf = 0;
    var mjx = window.MathJax;
    var startupPromise = watchMathStartup();

    // Never fire a concurrent typesetPromise() while MathJax startup typesetting is still running.
    if (startupPromise && !mathStartupSettled) {
      return;
    }

    var scopes = mathPendingScopes.slice();
    var wantFull = mathPendingFull;
    mathPendingScopes = [];
    mathPendingFull = false;

    if (!mjx || typeof mjx.typesetPromise !== "function") {
      runFitWideDisplayMath();
      return;
    }

    var startReady = startupPromise || Promise.resolve();
    mathReflowChain = mathReflowChain
      .then(function () { return startReady; })
      .then(function () {
        var cur = window.MathJax;
        if (!cur || typeof cur.typesetPromise !== "function") {
          runFitWideDisplayMath();
          return;
        }
        var targets = [];
        if (wantFull) {
          var mainEl = document.querySelector("#main-content, .main");
          if (mainEl && hasUnrenderedMath(mainEl)) {
            targets.push(mainEl);
          }
        } else {
          var candidates = dedupeConnectedScopes(scopes);
          for (var i = 0; i < candidates.length; i++) {
            if (hasUnrenderedMath(candidates[i])) {
              targets.push(candidates[i]);
            }
          }
        }
        if (!targets.length) {
          runFitWideDisplayMath();
          return;
        }
        return cur.typesetPromise(targets).then(function () {
          runFitWideDisplayMath();
        });
      })
      .catch(function () {
        runFitWideDisplayMath();
      });
  }

  function scheduleMathReflowFlush() {
    if (mathReflowRaf) return;
    mathReflowRaf = requestAnimationFrame(flushMathReflow);
  }

  function reflowMath(scopeEl) {
    if (scopeEl && scopeEl.nodeType === 1) {
      if (mathPendingScopes.indexOf(scopeEl) === -1) {
        mathPendingScopes.push(scopeEl);
      }
    } else {
      mathPendingFull = true;
    }
    watchMathStartup();
    scheduleMathReflowFlush();
  }

  function getHashTarget(hash) {
    if (!hash || hash.length <= 1 || hash.charAt(0) !== "#") return null;
    try { return document.getElementById(decodeURIComponent(hash.slice(1))); } catch (_e) { return null; }
  }

  function ensureArchiveOpenForTarget(el) {
    if (!el) return false;
    var changed = false;
    var cur = el;
    while (cur && cur !== document.body) {
      if (cur.tagName === "DETAILS" && !cur.open) {
        cur.open = true;
        changed = true;
      }
      if (document.documentElement.classList.contains("beginner-mode") &&
          cur.matches && cur.matches("details.details-proof, details.details-reading, details.details-script, [data-level='advanced'], [data-tier='L3']")) {
        cur.classList.add("beginner-force-show");
        changed = true;
      }
      cur = cur.parentElement;
    }
    if (el.tagName === "SECTION" && el.querySelector) {
      var innerFold = el.querySelector(":scope > details");
      if (innerFold && !innerFold.open) {
        innerFold.open = true;
        changed = true;
      }
    }
    if (changed) reflowMath(el.closest("details") || el);
    return changed;
  }

  function jumpToTarget(idOrEl) {
    var el = typeof idOrEl === "string"
      ? (idOrEl.charAt(0) === "#" ? getHashTarget(idOrEl) : document.getElementById(idOrEl))
      : idOrEl;
    if (!el) return false;
    ensureArchiveOpenForTarget(el);
    requestAnimationFrame(function () {
      var topbar = document.querySelector(".site-topbar");
      var offset = (topbar ? topbar.offsetHeight : 54) + 14;
      var y = el.getBoundingClientRect().top + window.scrollY - offset;
      window.scrollTo({ top: Math.max(0, y), left: 0, behavior: "smooth" });
    });
    return true;
  }

  function bindAnchorNavigation() {
    var handleHash = function () {
      var target = getHashTarget(window.location.hash);
      if (target) ensureArchiveOpenForTarget(target);
    };
    handleHash();
    window.addEventListener("hashchange", handleHash);
    document.addEventListener("click", function (e) {
      var a = e.target && e.target.closest ? e.target.closest('a[href^="#"]') : null;
      if (!a) return;
      var href = a.getAttribute("href");
      var target = getHashTarget(href);
      if (target) ensureArchiveOpenForTarget(target);
    });
    document.addEventListener("toggle", function (e) {
      if (e.target && e.target.tagName === "DETAILS" && e.target.open) {
        reflowMath(e.target);
      }
    }, true);
  }

  /* ---------------- 4. Interactive Waveform Audio Player Engine ---------------- */

  var audioPeaksMap = null;
  var activeAwp = null;
  var awpRafId = 0;
  var awpPlayIntentSeq = 0;
  var awpInstances = [];

  function normalizeAudioKey(src) {
    if (!src) return "";
    var clean = String(src).split(/[?#]/)[0].replace(/\\/g, "/");
    var m = clean.match(/((?:codes|assets)\/.+\.wav)$/i);
    if (m) return m[1];
    return clean.replace(/^(?:\.\.\/)+/, "").replace(/^\/+/, "");
  }

  function fmtSec(sec) {
    var v = Number.isFinite(sec) && sec > 0 ? sec : 0;
    return v.toFixed(2) + "s";
  }

  function stopAwpRaf() {
    if (awpRafId) {
      cancelAnimationFrame(awpRafId);
      awpRafId = 0;
    }
  }

  function pauseAllAudioExcept(exceptInst) {
    for (var i = 0; i < awpInstances.length; i++) {
      var inst = awpInstances[i];
      if (inst !== exceptInst && inst.audio && !inst.audio.paused) {
        try { inst.audio.pause(); } catch (_e) {}
      }
      if (inst !== exceptInst) {
        inst.root.classList.remove("is-playing");
        inst.playBtn.textContent = "▶";
        inst.playBtn.setAttribute("aria-label", IS_EN ? "Play audio" : "播放音频");
      }
    }
    if (!exceptInst) {
      ++awpPlayIntentSeq;
      stopAwpRaf();
      activeAwp = null;
    }
  }

  function hasKnownDur(inst) {
    if (inst.audio && Number.isFinite(inst.audio.duration) && inst.audio.duration > 0) {
      return true;
    }
    return inst.metaDur > 0;
  }

  function getInstDur(inst) {
    if (inst.audio && Number.isFinite(inst.audio.duration) && inst.audio.duration > 0) {
      return inst.audio.duration;
    }
    return inst.metaDur > 0 ? inst.metaDur : 1;
  }

  function formatAudioMeta(sr, channels) {
    var rate = Number(sr) || 0;
    if (rate > 0) {
      return rate + " Hz · " + (Number(channels) || 1) + "ch · " +
        (IS_EN ? "Click waveform to seek, ←/→ nudge" : "点击波形跳播 · ←/→ 微调");
    }
    return IS_EN ? "Click waveform to seek · ←/→ nudge" : "点击波形任意位置跳播 · ←/→ 键盘微调";
  }

  function drawWaveform(inst, progressRatio) {
    var canvas = inst.canvas;
    var stage = inst.stage;
    var rect = stage.getBoundingClientRect();
    var w = Math.max(120, Math.floor(rect.width || 360));
    var h = Math.max(36, Math.floor(rect.height || 58));
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    var ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    var cs = getComputedStyle(document.documentElement);
    var playedCol = (cs.getPropertyValue("--cobalt") || "#1C4A86").trim();
    var restCol = document.documentElement.dataset.theme === "dark" ? "#3B4757" : "#C9C2B3";
    var midCol = document.documentElement.dataset.theme === "dark" ? "#26303D" : "#E6E1D5";

    var midY = h / 2;
    ctx.fillStyle = midCol;
    ctx.fillRect(0, midY - 0.5, w, 1);

    var peaks = inst.peaks;
    var n = peaks.length;
    var barW = w / n;
    var playedX = Math.max(0, Math.min(1, progressRatio)) * w;
    var maxHalf = Math.max(4, (h - 8) / 2);

    for (var i = 0; i < n; i++) {
      var amp = peaks[i] / 100;
      var halfH = Math.max(1.5, amp * maxHalf);
      var x = i * barW;
      var bw = Math.max(1, barW - 0.8);
      ctx.fillStyle = (x + bw * 0.5) <= playedX ? playedCol : restCol;
      ctx.fillRect(x, midY - halfH, bw, halfH * 2);
    }
  }

  function syncPlayhead(inst, forcedTime) {
    var known = hasKnownDur(inst);
    var dur = known ? getInstDur(inst) : 0;
    var rawCur = forcedTime !== undefined && forcedTime !== null
      ? Number(forcedTime) || 0
      : ((inst.audio && inst.audio.currentTime) || 0);
    var cur = known ? Math.max(0, Math.min(dur, rawCur)) : Math.max(0, rawCur);
    var ratio = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;
    inst.playhead.style.left = (ratio * 100).toFixed(3) + "%";
    inst.timeEl.textContent = fmtSec(cur) + " / " + (known ? fmtSec(dur) : "--");
    inst.stage.setAttribute("aria-valuemax", known ? dur.toFixed(2) : "0");
    inst.stage.setAttribute("aria-valuenow", cur.toFixed(2));
    drawWaveform(inst, ratio);
  }

  function awpTickRaf() {
    if (!activeAwp || !activeAwp.audio || !activeAwp.audio.isConnected ||
        activeAwp.audio.paused || activeAwp.audio.ended) {
      stopAwpRaf();
      return;
    }
    syncPlayhead(activeAwp);
    awpRafId = requestAnimationFrame(awpTickRaf);
  }

  function seekAndPlay(inst, targetSec, shouldPlay) {
    var mySeq = ++awpPlayIntentSeq;
    var dur = getInstDur(inst);
    var clamped = Math.max(0, Math.min(dur, Number(targetSec) || 0));
    syncPlayhead(inst, clamped);

    var doSeek = function (seekTarget, wantPlay, intentSeq) {
      if (!inst.audio.isConnected) return;
      var realDur = getInstDur(inst);
      var maxT = wantPlay ? Math.max(0, realDur - 0.02) : realDur;
      var safeT = Math.max(0, Math.min(maxT, seekTarget));
      try { inst.audio.currentTime = safeT; } catch (_e) {}
      syncPlayhead(inst, safeT);
      if (wantPlay && intentSeq === awpPlayIntentSeq) {
        pauseAllAudioExcept(inst);
        var p = inst.audio.play();
        if (p && typeof p.catch === "function") p.catch(function () {});
      }
    };

    if (inst.audio.readyState === 0) {
      inst.audio._pendingSeek = { target: clamped, shouldPlay: Boolean(shouldPlay), seq: mySeq };
      if (!inst.audio._pendingSeekBound) {
        inst.audio._pendingSeekBound = true;
        inst.audio.addEventListener("loadedmetadata", function () {
          inst.audio._pendingSeekBound = false;
          var req = inst.audio._pendingSeek;
          inst.audio._pendingSeek = null;
          if (req) doSeek(req.target, req.shouldPlay, req.seq);
        }, { once: true });
        try { inst.audio.load(); } catch (_e) {}
      }
    } else {
      inst.audio._pendingSeek = null;
      doSeek(clamped, Boolean(shouldPlay), mySeq);
    }
  }

  function redrawAllWaveforms() {
    for (var i = 0; i < awpInstances.length; i++) {
      syncPlayhead(awpInstances[i]);
    }
  }

  function fallbackPeaks(count) {
    var arr = [];
    for (var i = 0; i < count; i++) {
      var x = i / count;
      arr.push(Math.round(22 + 34 * Math.abs(Math.sin(x * Math.PI * 7)) * Math.sin(x * Math.PI)));
    }
    return arr;
  }

  function upgradeAudioElement(audioEl) {
    if (!audioEl || audioEl.dataset.awpReady === "1") return null;
    audioEl.dataset.awpReady = "1";

    var rawSrc = audioEl.getAttribute("src") || (audioEl.querySelector("source") && audioEl.querySelector("source").getAttribute("src")) || "";
    var relKey = normalizeAudioKey(rawSrc);
    var label = audioEl.getAttribute("aria-label") || relKey.split("/").pop() || (IS_EN ? "Audio sample" : "音频样本");
    var rec = audioPeaksMap && audioPeaksMap[relKey] ? audioPeaksMap[relKey] : null;
    var peaks = rec && Array.isArray(rec.peaks) && rec.peaks.length ? rec.peaks : fallbackPeaks(160);
    var metaDur = rec && Number(rec.duration_sec) > 0 ? Number(rec.duration_sec) : 0;
    var sr = rec && rec.sample_rate ? rec.sample_rate : 0;

    var wrap = document.createElement("div");
    wrap.className = "audio-wave-player";
    wrap.dataset.audioKey = relKey;

    var metaText = formatAudioMeta(sr, rec && rec.channels);

    wrap.innerHTML =
      '<div class="awp-header">' +
        '<div class="awp-left">' +
          '<button type="button" class="awp-play-btn" aria-label="' + escHtml(IS_EN ? "Play audio" : "播放音频") + '">▶</button>' +
          '<span class="awp-title" title="' + escHtml(label) + '">' + escHtml(label) + "</span>" +
        "</div>" +
        '<div class="awp-controls">' +
          '<span class="awp-time">0.00s / ' + escHtml(metaDur > 0 ? fmtSec(metaDur) : "--") + "</span>" +
          '<span class="awp-rates" role="group" aria-label="' + escHtml(IS_EN ? "Playback speed" : "播放倍速") + '">' +
            '<button type="button" class="awp-rate-btn" data-rate="0.75" aria-pressed="false">0.75×</button>' +
            '<button type="button" class="awp-rate-btn active" data-rate="1" aria-pressed="true">1×</button>' +
            '<button type="button" class="awp-rate-btn" data-rate="1.25" aria-pressed="false">1.25×</button>' +
          "</span>" +
        "</div>" +
      "</div>" +
      '<div class="awp-wave-stage" tabindex="0" role="slider" aria-label="' + escHtml(label) + '" aria-valuemin="0" aria-valuemax="' + escHtml(metaDur.toFixed(2)) + '" aria-valuenow="0">' +
        '<canvas class="awp-canvas"></canvas>' +
        '<div class="awp-playhead" aria-hidden="true"></div>' +
        '<div class="awp-hover-line" aria-hidden="true"></div>' +
        '<span class="awp-hover-tip" aria-hidden="true">0.00s</span>' +
      "</div>" +
      '<div class="awp-meta"><span>' + escHtml(metaText) + "</span></div>";

    audioEl.parentNode.insertBefore(wrap, audioEl);
    audioEl.classList.add("awp-native-audio");
    audioEl.removeAttribute("controls");
    wrap.appendChild(audioEl);

    var inst = {
      root: wrap,
      audio: audioEl,
      relKey: relKey,
      peaks: peaks,
      metaDur: metaDur,
      playBtn: wrap.querySelector(".awp-play-btn"),
      timeEl: wrap.querySelector(".awp-time"),
      metaEl: wrap.querySelector(".awp-meta span"),
      stage: wrap.querySelector(".awp-wave-stage"),
      canvas: wrap.querySelector(".awp-canvas"),
      playhead: wrap.querySelector(".awp-playhead"),
      hoverLine: wrap.querySelector(".awp-hover-line"),
      hoverTip: wrap.querySelector(".awp-hover-tip")
    };

    inst.playBtn.addEventListener("click", function () {
      ++awpPlayIntentSeq;
      if (audioEl.paused) {
        pauseAllAudioExcept(inst);
        var p = audioEl.play();
        if (p && typeof p.catch === "function") p.catch(function () {});
      } else {
        audioEl.pause();
      }
    });

    wrap.querySelectorAll(".awp-rate-btn").forEach(function (rb) {
      rb.addEventListener("click", function () {
        var r = Number(rb.dataset.rate) || 1;
        audioEl.playbackRate = r;
        audioEl.defaultPlaybackRate = r;
        wrap.querySelectorAll(".awp-rate-btn").forEach(function (b) {
          var match = b === rb;
          b.classList.toggle("active", match);
          b.setAttribute("aria-pressed", String(match));
        });
      });
    });

    var ratioFromClientX = function (clientX) {
      var rect = inst.stage.getBoundingClientRect();
      if (!rect.width) return 0;
      return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    };

    inst.stage.addEventListener("mousemove", function (e) {
      var ratio = ratioFromClientX(e.clientX);
      var sec = ratio * getInstDur(inst);
      inst.stage.classList.add("is-hovering");
      inst.hoverLine.style.left = (ratio * 100).toFixed(2) + "%";
      inst.hoverTip.textContent = fmtSec(sec);
      inst.hoverTip.style.left = (ratio * 100).toFixed(2) + "%";
      inst.hoverTip.style.transform = ratio < 0.12 ? "translateX(4px)" : (ratio > 0.88 ? "translateX(calc(-100% - 4px))" : "translateX(-50%)");
    });
    inst.stage.addEventListener("mouseleave", function () {
      inst.stage.classList.remove("is-hovering");
    });
    inst.stage.addEventListener("click", function (e) {
      var ratio = ratioFromClientX(e.clientX);
      seekAndPlay(inst, ratio * getInstDur(inst), true);
    });
    inst.stage.addEventListener("keydown", function (e) {
      var cur = audioEl._pendingSeek ? audioEl._pendingSeek.target : (audioEl.currentTime || 0);
      var step = e.shiftKey ? 5 : 1;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        seekAndPlay(inst, cur - step, !audioEl.paused);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        seekAndPlay(inst, cur + step, !audioEl.paused);
      } else if (e.key === "Home") {
        e.preventDefault();
        seekAndPlay(inst, 0, !audioEl.paused);
      } else if (e.key === "End") {
        e.preventDefault();
        seekAndPlay(inst, getInstDur(inst), false);
      } else if (e.key === " ") {
        e.preventDefault();
        inst.playBtn.click();
      }
    });

    audioEl.addEventListener("play", function () {
      pauseAllAudioExcept(inst);
      activeAwp = inst;
      wrap.classList.add("is-playing");
      inst.playBtn.textContent = "❚❚";
      inst.playBtn.setAttribute("aria-label", IS_EN ? "Pause audio" : "暂停音频");
      syncPlayhead(inst);
      stopAwpRaf();
      awpRafId = requestAnimationFrame(awpTickRaf);
    });
    audioEl.addEventListener("pause", function () {
      wrap.classList.remove("is-playing");
      inst.playBtn.textContent = "▶";
      inst.playBtn.setAttribute("aria-label", IS_EN ? "Play audio" : "播放音频");
      if (activeAwp === inst) stopAwpRaf();
      syncPlayhead(inst);
    });
    audioEl.addEventListener("ended", function () {
      wrap.classList.remove("is-playing");
      inst.playBtn.textContent = "▶";
      if (activeAwp === inst) { stopAwpRaf(); activeAwp = null; }
      syncPlayhead(inst);
    });
    audioEl.addEventListener("timeupdate", function () { syncPlayhead(inst); });
    audioEl.addEventListener("seeked", function () { syncPlayhead(inst); });
    audioEl.addEventListener("loadedmetadata", function () { syncPlayhead(inst); });

    awpInstances.push(inst);
    syncPlayhead(inst, 0);
    return inst;
  }

  function initAudioPlayers() {
    var audios = document.querySelectorAll("audio");
    if (!audios.length) return;

    if (window.location.protocol === "file:" && !document.querySelector(".awp-file-warn")) {
      var warn = document.createElement("div");
      warn.className = "awp-file-warn";
      warn.innerHTML = IS_EN
        ? 'Opened via <code>file://</code>: some browsers restrict local audio seeking. Run <code>python3 scripts/serve_site.py</code> for full HTTP 206 waveform scrubbing.'
        : '当前通过 <code>file://</code> 打开页面，部分浏览器不支持本地音频拖动跳播；建议运行 <code>python3 scripts/serve_site.py</code> 启动支持 HTTP 206 的本地预览服务。';
      audios[0].parentNode.insertBefore(warn, audios[0]);
    }

    var applyPeaks = function (payload) {
      if (payload && payload.files && typeof payload.files === "object") {
        audioPeaksMap = payload.files;
      } else if (payload && typeof payload === "object") {
        audioPeaksMap = payload;
      }
      audios.forEach(upgradeAudioElement);
      if (audioPeaksMap) {
        for (var i = 0; i < awpInstances.length; i++) {
          var inst = awpInstances[i];
          var rec = audioPeaksMap[inst.relKey];
          if (rec) {
            if (Array.isArray(rec.peaks) && rec.peaks.length) {
              inst.peaks = rec.peaks;
            }
            if (Number(rec.duration_sec) > 0) {
              inst.metaDur = Number(rec.duration_sec);
            }
            if (inst.metaEl && Number(rec.sample_rate) > 0) {
              inst.metaEl.textContent = formatAudioMeta(rec.sample_rate, rec.channels);
            }
            syncPlayhead(inst);
          }
        }
      }
    };

    if (window.OMNI_AUDIO_PEAKS) {
      applyPeaks(window.OMNI_AUDIO_PEAKS);
      return;
    }

    // Upgrade immediately so UI is responsive, then hydrate exact 160-bin peaks when fetch resolves
    audios.forEach(upgradeAudioElement);
    if (typeof fetch === "function" && window.location.protocol !== "file:") {
      fetch(getSiteRootPrefix() + "assets/audio_peaks.json")
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (data) { if (data) applyPeaks(data); })
        .catch(function () {});
    }

    window.addEventListener("resize", function () {
      redrawAllWaveforms();
    });
  }

  /* ---------------- 5. Glossary & Symbol Hover Tooltip ---------------- */

  var glossaryIndex = Object.create(null);
  var glossaryCatLabels = Object.create(null);
  var tooltipEl = null;
  var tooltipHideTimer = null;

  function loadGlossaryIndex() {
    var raw = window.OMNI_GLOSSARY_DATA;
    if (!raw) return false;
    var count = 0;

    if (typeof raw === "object" && Array.isArray(raw.categories)) {
      for (var ci = 0; ci < raw.categories.length; ci++) {
        var c = raw.categories[ci];
        if (!c || !c.id) continue;
        glossaryCatLabels[String(c.id).toLowerCase()] = IS_EN
          ? (c.label_en || c.label_zh || c.id)
          : (c.label_zh || c.label_en || c.id);
      }
    }

    var registerKey = function (key, entry) {
      var norm = String(key || "").trim().toLowerCase();
      if (norm && !glossaryIndex[norm]) {
        glossaryIndex[norm] = entry;
        count++;
      }
    };

    if (typeof raw === "object" && raw.tooltip_map && typeof raw.tooltip_map === "object") {
      Object.keys(raw.tooltip_map).forEach(function (k) {
        var tip = raw.tooltip_map[k];
        if (!tip || typeof tip !== "object") return;
        registerKey(k, {
          id: tip.id || "",
          title: tip.title || k,
          cat: tip.cat || "",
          plain: tip.def || tip.plain || "",
          ref: tip.ref || "",
          url: tip.url || ""
        });
      });
    }

    var items = [];
    if (Array.isArray(raw)) {
      items = raw;
    } else if (typeof raw === "object") {
      if (Array.isArray(raw.terms)) items = items.concat(raw.terms);
      if (Array.isArray(raw.items)) items = items.concat(raw.items);
      if (Array.isArray(raw.symbols)) items = items.concat(raw.symbols);
      if (Array.isArray(raw.collisions)) items = items.concat(raw.collisions);
      if (raw.byKey && typeof raw.byKey === "object") {
        Object.keys(raw.byKey).forEach(function (k) {
          var entry = raw.byKey[k];
          if (entry && typeof entry === "object") items.push(entry);
        });
      }
    }
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      if (!it || typeof it !== "object") continue;
      var keys = [];
      if (it.abbr) keys.push(it.abbr);
      if (it.zh) keys.push(it.zh);
      if (it.en) keys.push(it.en);
      if (it.term) keys.push(it.term);
      if (it.name) keys.push(it.name);
      if (it.symbol) keys.push(it.symbol);
      if (it.id) keys.push(it.id);
      if (Array.isArray(it.aliases)) keys = keys.concat(it.aliases);
      for (var j = 0; j < keys.length; j++) {
        registerKey(keys[j], it);
      }
    }
    return count > 0;
  }

  function ensureTooltip() {
    if (tooltipEl) return tooltipEl;
    tooltipEl = document.createElement("div");
    tooltipEl.className = "term-tooltip";
    tooltipEl.setAttribute("role", "tooltip");
    tooltipEl.addEventListener("mouseenter", function () { clearTimeout(tooltipHideTimer); });
    tooltipEl.addEventListener("mouseleave", scheduleHideTooltip);
    document.body.appendChild(tooltipEl);
    return tooltipEl;
  }

  function scheduleHideTooltip() {
    clearTimeout(tooltipHideTimer);
    tooltipHideTimer = setTimeout(function () {
      if (tooltipEl) tooltipEl.classList.remove("is-open");
    }, 180);
  }

  function showTermTooltip(triggerEl, entry) {
    if (!entry) return;
    clearTimeout(tooltipHideTimer);
    var tip = ensureTooltip();
    var title = entry.title
      || (IS_EN
        ? (entry.en || entry.term || entry.name || entry.symbol || "")
        : (entry.zh && entry.en && entry.zh !== entry.en
          ? (entry.zh + " (" + entry.en + ")")
          : (entry.zh || entry.en || entry.term || entry.name || entry.symbol || "")));
    var rawCat = entry.category || entry.group || entry.cat || "";
    var cat = (rawCat && glossaryCatLabels[String(rawCat).toLowerCase()])
      || rawCat
      || (IS_EN ? "Glossary" : "术语");
    var body = entry.plain || entry.def || (IS_EN ? (entry.def_en || entry.def_zh) : (entry.def_zh || entry.def_en))
      || entry.short || entry.summary || entry.definition || entry.desc || "";
    var glossaryPage = getSiteRootPrefix() + "glossary.html";
    var anchor = entry.id || entry.anchor || "";
    var href;
    if (anchor && /^(?:gl-|sym-|col-)/i.test(String(anchor))) {
      href = glossaryPage + "#" + encodeURIComponent(anchor);
    } else if (entry.url && /^glossary\.html(?:#|$)/i.test(String(entry.url))) {
      href = getSiteRootPrefix() + entry.url;
    } else if (entry.url && isSafeHref(entry.url)) {
      href = entry.url;
    } else {
      href = glossaryPage + (anchor ? "#" + encodeURIComponent(anchor) : "");
    }

    tip.innerHTML =
      '<div class="term-tooltip-head">' +
        '<span class="term-tooltip-title">' + escHtml(title) + "</span>" +
        '<span class="term-tooltip-cat">' + escHtml(cat) + "</span>" +
      "</div>" +
      '<div class="term-tooltip-body">' + fmtRich(body) + "</div>" +
      '<div class="term-tooltip-foot"><a href="' + escHtml(href) + '">' +
        escHtml(IS_EN ? "Open in Glossary →" : "跳转术语词典 →") + "</a></div>";

    tip.classList.add("is-open");
    var r = triggerEl.getBoundingClientRect();
    var tw = tip.offsetWidth || 300;
    var th = tip.offsetHeight || 110;
    var left = Math.max(12, Math.min(window.innerWidth - tw - 12, r.left));
    var top = (r.bottom + 8 + th <= window.innerHeight) ? (r.bottom + 8) : Math.max(12, r.top - th - 8);
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }

  function initGlossaryTooltips() {
    if (!loadGlossaryIndex()) return;

    var bindTrigger = function (el, key) {
      if (!el || el.dataset.termBound === "1") return;
      var normKey = String(key || "").trim().toLowerCase();
      if (!normKey) return;
      var entry = glossaryIndex[normKey];
      if (!entry) return;
      el.dataset.termBound = "1";
      el.classList.add("term-trigger");
      if (!el.hasAttribute("data-term")) el.setAttribute("data-term", String(key).trim());
      if (!el.hasAttribute("tabindex")) el.setAttribute("tabindex", "0");
      el.addEventListener("mouseenter", function () { showTermTooltip(el, entry); });
      el.addEventListener("mouseleave", scheduleHideTooltip);
      el.addEventListener("focus", function () { showTermTooltip(el, entry); });
      el.addEventListener("blur", scheduleHideTooltip);
      el.addEventListener("click", function (e) {
        if (el.tagName !== "A") {
          e.preventDefault();
          showTermTooltip(el, entry);
        }
      });
    };

    document.querySelectorAll("[data-term], [data-symbol], .term-trigger").forEach(function (el) {
      var key = el.dataset.term || el.dataset.symbol || el.textContent;
      bindTrigger(el, key);
    });

    // Safely auto-tag exact glossary acronyms & terms inside prose .content code capsules
    document.querySelectorAll(".content code").forEach(function (codeEl) {
      if (!codeEl || codeEl.dataset.termBound === "1") return;
      if (codeEl.closest("pre, a, #glossary-app, #ecosystem-app, .no-term-tooltip")) return;
      var txt = (codeEl.textContent || "").trim();
      if (txt.length < 2 || txt.length > 40) return;
      if (/^[-./0-9\s]+$/.test(txt)) return;
      if (glossaryIndex[txt.toLowerCase()]) {
        bindTrigger(codeEl, txt);
      }
    });

    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && tooltipEl) tooltipEl.classList.remove("is-open");
    });
  }

  /* ---------------- 6. Click-to-Activate Micro-Simulators ---------------- */

  var simHeightListenerBound = false;

  function initSimEmbeds() {
    if (!simHeightListenerBound) {
      simHeightListenerBound = true;
      window.addEventListener("message", function (e) {
        if (!e || !e.data || typeof e.data !== "object") return;
        if (e.data.type !== "omni-lab-height") return;
        var h = Number(e.data.height);
        if (!Number.isFinite(h) || h <= 0) return;
        var frames = document.querySelectorAll(".sim-embed-iframe");
        for (var i = 0; i < frames.length; i++) {
          if (frames[i].contentWindow === e.source) {
            var clamped = Math.min(Math.max(460, Math.ceil(h) + 16), 2800);
            frames[i].style.height = clamped + "px";
            break;
          }
        }
      });
    }

    document.querySelectorAll(".sim-embed-card[data-sim-src]").forEach(function (card) {
      var btn = card.querySelector(".sim-activate-btn");
      var stage = card.querySelector(".sim-embed-stage");
      if (!btn || !stage) return;
      btn.addEventListener("click", function () {
        var active = card.classList.toggle("is-active");
        if (active) {
          if (!stage.querySelector("iframe")) {
            var rawSrc = card.dataset.simSrc || "";
            if (!isSafeHref(rawSrc)) return;
            var sep = rawSrc.indexOf("?") === -1 ? "?" : "&";
            var src = rawSrc.indexOf("embed=1") === -1 ? (rawSrc + sep + "embed=1") : rawSrc;
            if (IS_EN && src.indexOf("lang=") === -1) src += "&lang=en";
            var curTheme = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
            if (src.indexOf("theme=") === -1 && curTheme === "dark") {
              src += "&theme=dark";
            }
            var iframe = document.createElement("iframe");
            iframe.className = "sim-embed-iframe";
            iframe.setAttribute("title", card.dataset.simTitle || (IS_EN ? "Interactive micro-simulator" : "交互微模拟器"));
            iframe.addEventListener("load", function () {
              try {
                if (iframe.contentWindow) {
                  var liveTheme = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
                  iframe.contentWindow.postMessage({ type: "omni-theme", theme: liveTheme }, "*");
                  iframe.contentWindow.postMessage({ type: "omni-request-height" }, "*");
                }
              } catch (_e) {}
            });
            iframe.src = src;
            stage.appendChild(iframe);
          }
          btn.textContent = IS_EN ? "Collapse Simulator" : "收起微模拟器";
          btn.setAttribute("aria-expanded", "true");
        } else {
          btn.textContent = IS_EN ? "Launch Simulator" : "点击展开交互微模拟器";
          btn.setAttribute("aria-expanded", "false");
        }
      });
    });
  }

  /* ---------------- 7. Right On-This-Page TOC ScrollSpy & Mobile Drawer ---------------- */

  function initPageTocAndControls() {
    // Bind topbar controls
    document.querySelectorAll("[data-toggle-theme]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var cur = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        applyTheme(cur, true);
      });
    });
    document.querySelectorAll("[data-toggle-beginner]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var on = !document.documentElement.classList.contains("beginner-mode");
        applyBeginnerMode(on, true);
        showToast(IS_EN
          ? (on ? "Beginner mode: hiding advanced proofs" : "Full mode: showing all derivations")
          : (on ? "已切至新手精简模式（隐藏高阶推导与扩展阅读）" : "已切回完整推导模式"));
      });
    });
    document.querySelectorAll("[data-toggle-proofs]").forEach(function (btn) {
      btn.addEventListener("click", function () { togglePageProofs(btn); });
    });

    // Exclusive topbar dropdowns + Escape close
    document.addEventListener("click", function (e) {
      var openMenus = document.querySelectorAll("details.topnav-dropdown[open]");
      openMenus.forEach(function (m) {
        if (!m.contains(e.target)) m.open = false;
      });
    });
    document.querySelectorAll("details.topnav-dropdown").forEach(function (dd) {
      dd.addEventListener("toggle", function () {
        if (!dd.open) return;
        document.querySelectorAll("details.topnav-dropdown[open]").forEach(function (other) {
          if (other !== dd) other.open = false;
        });
      });
    });

    // Mobile rail drawer
    var rail = document.querySelector(".sidebar, .rail");
    var backdrop = document.querySelector(".drawer-backdrop");
    if (rail && !backdrop) {
      backdrop = document.createElement("div");
      backdrop.className = "drawer-backdrop";
      document.body.appendChild(backdrop);
    }
    var closeRail = function () {
      if (rail) rail.classList.remove("open");
      if (backdrop) backdrop.classList.remove("open");
      document.querySelectorAll("[data-toggle-rail]").forEach(function (b) {
        b.setAttribute("aria-expanded", "false");
      });
    };
    document.querySelectorAll("[data-toggle-rail]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        if (!rail) return;
        var open = rail.classList.toggle("open");
        if (open) {
          var dr = rail.querySelector(".sidebar-drawer");
          if (dr) dr.open = true;
        }
        if (backdrop) backdrop.classList.toggle("open", open);
        btn.setAttribute("aria-expanded", String(open));
      });
    });
    if (backdrop) backdrop.addEventListener("click", closeRail);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") {
        closeRail();
        document.querySelectorAll("details.topnav-dropdown[open]").forEach(function (m) { m.open = false; });
      }
    });

    // Populate or bind Right On-This-Page TOC ScrollSpy
    var tocNav = document.querySelector(".page-toc");
    var mainEl = document.querySelector("#main-content, .main");
    if (tocNav && mainEl) {
      var list = tocNav.querySelector(".page-toc-list");
      var headings = mainEl.querySelectorAll("h2[id], h3[id]");
      if (list && !list.children.length && headings.length) {
        var frag = document.createDocumentFragment();
        headings.forEach(function (h) {
          var li = document.createElement("li");
          var a = document.createElement("a");
          a.className = "page-toc-link toc-lvl-" + (h.tagName === "H3" ? "3" : "2");
          a.href = "#" + h.id;
          a.textContent = (h.textContent || "").trim();
          li.appendChild(a);
          frag.appendChild(li);
        });
        list.appendChild(frag);
      }
      var tocLinks = Array.prototype.slice.call(tocNav.querySelectorAll(".page-toc-link"));
      if (tocLinks.length && typeof IntersectionObserver === "function") {
        var byId = Object.create(null);
        tocLinks.forEach(function (a) {
          var id = (a.getAttribute("href") || "").replace(/^#/, "");
          if (id) byId[id] = a;
        });
        var io = new IntersectionObserver(function (entries) {
          entries.forEach(function (en) {
            if (en.isIntersecting && byId[en.target.id]) {
              tocLinks.forEach(function (a) { a.classList.remove("active"); });
              byId[en.target.id].classList.add("active");
            }
          });
        }, { rootMargin: "-12% 0px -75% 0px", threshold: 0 });
        headings.forEach(function (h) { io.observe(h); });
      }
    }
  }

  /* ---------------- Boot ---------------- */

  function boot() {
    var savedTheme = "light";
    var savedBeginner = false;
    try {
      savedTheme = localStorage.getItem(THEME_KEY) || document.documentElement.dataset.theme || "light";
      savedBeginner = localStorage.getItem(BEGINNER_KEY) === "1" || document.documentElement.classList.contains("beginner-mode");
    } catch (_e) {}
    applyTheme(savedTheme, false);
    applyBeginnerMode(savedBeginner, false);

    initPageTocAndControls();
    watchMathStartup();
    bindAnchorNavigation();
    initAudioPlayers();
    initGlossaryTooltips();
    initSimEmbeds();
  }

  root.OmniSite = {
    escHtml: escHtml,
    fmtRich: fmtRich,
    showToast: showToast,
    applyTheme: applyTheme,
    applyBeginnerMode: applyBeginnerMode,
    togglePageProofs: togglePageProofs,
    ensureArchiveOpenForTarget: ensureArchiveOpenForTarget,
    jumpTo: jumpToTarget,
    pauseAllAudio: function () { pauseAllAudioExcept(null); },
    initAudioPlayers: initAudioPlayers
  };
  root.escHtml = root.escHtml || escHtml;
  root.fmtRich = root.fmtRich || fmtRich;
  root.ensureArchiveOpenForTarget = root.ensureArchiveOpenForTarget || ensureArchiveOpenForTarget;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot, { once: true });
  } else {
    boot();
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
