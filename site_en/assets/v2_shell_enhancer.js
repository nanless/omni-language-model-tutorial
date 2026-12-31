/* Sidebar Track Filter, Progress Tracking (omni_progress_v1) & Labs Hub Filter */
(function () {
  "use strict";
  var PROGRESS_KEY = "omni_progress_v1";
  var TRACK_COMPAT_KEY = "omni_guided_track";
  var isEn = (document.documentElement.getAttribute("data-lang") || "").toLowerCase() === "en";

  var V3_ALIAS_MAP = {
    zero_ramp: "zero_ramp",
    llm_builder: "llm_builder",
    tech_lead: "tech_lead",
    full_research: "full_research",
    sprint: "tech_lead",
    weekend: "tech_lead",
    builder: "llm_builder",
    agent: "llm_builder",
    research: "full_research",
    all: "full_research"
  };

  var V2_ALIAS_MAP = {
    weekend: "weekend",
    agent: "agent",
    research: "research",
    sprint: "weekend",
    tech_lead: "weekend",
    builder: "agent",
    llm_builder: "agent",
    zero_ramp: "agent",
    full_research: "research",
    all: "research"
  };

  function getSiteTracksMap() {
    var raw = window.OMNI_SITE_TRACKS;
    return (raw && typeof raw === "object" && Object.keys(raw).length > 0) ? raw : null;
  }

  function getDefaultFullTrackId() {
    var map = getSiteTracksMap();
    if (map && map.full_research) return "full_research";
    if (map && map.research) return "research";
    return "full_research";
  }

  function normalizeCanonicalTrack(rawId) {
    var clean = String(rawId || "").toLowerCase().trim();
    if (!clean) return "";
    var map = getSiteTracksMap();
    if (map) {
      if (map[clean]) return clean;
      var v3c = V3_ALIAS_MAP[clean];
      if (v3c && map[v3c]) return v3c;
      var v2c = V2_ALIAS_MAP[clean];
      if (v2c && map[v2c]) return v2c;
      return "";
    }
    return V3_ALIAS_MAP[clean] || "";
  }

  function mergeUniqueStrings(lists) {
    var out = [];
    var seen = Object.create(null);
    for (var i = 0; i < lists.length; i++) {
      var arr = lists[i];
      if (!Array.isArray(arr)) continue;
      for (var j = 0; j < arr.length; j++) {
        var item = String(arr[j] || "").trim();
        if (item && !seen[item]) {
          seen[item] = true;
          out.push(item);
        }
      }
    }
    return out;
  }

  function readProgress() {
    try {
      var raw = localStorage.getItem(PROGRESS_KEY);
      if (!raw) return {};
      var parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (_e) {
      return {};
    }
  }

  function resolveSavedTrack(prog) {
    var raw = (prog && (prog.track || prog.activeTrack)) || "";
    if (!raw) {
      try { raw = localStorage.getItem(TRACK_COMPAT_KEY) || ""; } catch (_e) {}
    }
    return normalizeCanonicalTrack(raw) || getDefaultFullTrackId();
  }

  function writeProgress(patch, opts) {
    var prev = readProgress();
    var next = Object.assign({ version: 1 }, prev, patch || {});
    var rawTrack = (patch && (patch.track || patch.activeTrack)) || prev.track || prev.activeTrack || "";
    var normTrack = normalizeCanonicalTrack(rawTrack);
    if (normTrack) {
      next.track = normTrack;
      next.activeTrack = normTrack;
      var map = getSiteTracksMap();
      if (map && map[normTrack] && Array.isArray(map[normTrack].chapters)) {
        next.trackStops = map[normTrack].chapters.slice();
      }
    }
    var prevVisited = Array.isArray(prev.visited) ? prev.visited : [];
    var patchVisited = patch && Array.isArray(patch.visited) ? patch.visited : [];
    var prevCompleted = mergeUniqueStrings([prev.completedChapters, prev.completed]);
    var patchCompleted = mergeUniqueStrings([patch && patch.completedChapters, patch && patch.completed]);
    next.completedChapters = mergeUniqueStrings([prevCompleted, patchCompleted]);
    next.completed = next.completedChapters.slice();
    next.visited = mergeUniqueStrings([prevVisited, patchVisited, next.completedChapters]);

    var page = (patch && patch.lastPage) || (patch && patch.lastVisited && patch.lastVisited.page) || next.lastPage || (next.lastVisited && next.lastVisited.page) || "";
    var title = (patch && patch.lastTitle) || (patch && patch.lastVisited && patch.lastVisited.title) || next.lastTitle || (next.lastVisited && next.lastVisited.title) || "";
    if (page) {
      next.lastPage = page;
      if (title) next.lastTitle = title;
      var prevLv = prev.lastVisited && typeof prev.lastVisited === "object" ? prev.lastVisited : null;
      var keepScroll = (prevLv && prevLv.page === page && typeof prevLv.scrollPct === "number") ? prevLv.scrollPct : 0;
      var patchScroll = (patch && patch.lastVisited && typeof patch.lastVisited.scrollPct === "number") ? patch.lastVisited.scrollPct : keepScroll;
      next.lastVisited = {
        page: page,
        title: title || page,
        scrollPct: patchScroll,
        timestamp: Date.now()
      };
    }
    next.updatedAt = Date.now();
    try {
      localStorage.setItem(PROGRESS_KEY, JSON.stringify(next));
      if (next.track) localStorage.setItem(TRACK_COMPAT_KEY, String(next.track));
    } catch (_e) {}
    if (!(opts && opts.silentEvent)) {
      try {
        window.dispatchEvent(new CustomEvent("omni:progress-change", {
          detail: { source: "v2-enhancer", track: next.track || "" }
        }));
      } catch (_e) {}
    }
    return next;
  }

  /* Record chapter/exercise/handbook visits cleanly (skip index.html so new visitors stay clean) */
  var pathName = (window.location.pathname || "").split("/").pop() || "";
  var isTrackablePage = /^(?:\d{2}[a-z]?_|ex\d{2}_)/.test(pathName) && pathName.endsWith(".html");
  if (isTrackablePage) {
    var cur = readProgress();
    var visited = mergeUniqueStrings([cur.visited, cur.completedChapters, [pathName]]);
    var h1 = document.querySelector(".main h1");
    var pageTitle = h1 ? (h1.textContent || "").trim() : document.title;
    writeProgress({ visited: visited, lastPage: pathName, lastTitle: pageTitle }, { silentEvent: true });
  }

  /* Sidebar Track Filter & Progress Slot */
  var trackSlot = document.querySelector("[data-sidebar-track-slot]");
  if (trackSlot) {
    var pills = Array.prototype.slice.call(trackSlot.querySelectorAll("[data-sidebar-track]"));
    var progText = trackSlot.querySelector("[data-sidebar-progress-text]");
    var progFill = trackSlot.querySelector("[data-sidebar-progress-fill]");
    var navItems = Array.prototype.slice.call(document.querySelectorAll(".sidebar .nav-list li[data-ch-id]"));
    var availablePillIds = pills.map(function (b) {
      return b.getAttribute("data-sidebar-track") || "";
    });

    function canonicalToPillId(canonicalId) {
      var norm = normalizeCanonicalTrack(canonicalId) || getDefaultFullTrackId();
      if (availablePillIds.indexOf(norm) !== -1) return norm;
      if (norm === "full_research" || norm === "research") {
        if (availablePillIds.indexOf("all") !== -1) return "all";
      }
      var map = getSiteTracksMap();
      if (map && map[norm] && map[norm].isFull && availablePillIds.indexOf("all") !== -1) {
        return "all";
      }
      return availablePillIds.indexOf("all") !== -1 ? "all" : (availablePillIds[0] || "all");
    }

    function pillToCanonicalId(pillId) {
      if (!pillId || pillId === "all") return getDefaultFullTrackId();
      return normalizeCanonicalTrack(pillId) || getDefaultFullTrackId();
    }

    function applySidebarTrack(canonicalTrackId) {
      var normTrack = normalizeCanonicalTrack(canonicalTrackId) || getDefaultFullTrackId();
      var activePillId = canonicalToPillId(normTrack);
      var prog = readProgress();
      var donePages = mergeUniqueStrings([prog.visited, prog.completedChapters]);
      var map = getSiteTracksMap();
      var trackObj = (map && map[normTrack]) ? map[normTrack] : null;
      var isFull = !trackObj ? (activePillId === "all") : Boolean(trackObj.isFull || normTrack === "full_research" || normTrack === "research");
      var trackChapters = (trackObj && Array.isArray(trackObj.chapters)) ? trackObj.chapters : null;
      var trackSet = null;
      if (trackChapters) {
        trackSet = Object.create(null);
        for (var t = 0; t < trackChapters.length; t++) trackSet[trackChapters[t]] = true;
      }

      for (var i = 0; i < pills.length; i++) {
        var active = pills[i].getAttribute("data-sidebar-track") === activePillId;
        pills[i].classList.toggle("is-active", active);
        pills[i].setAttribute("aria-pressed", active ? "true" : "false");
      }

      var navTotal = 0;
      var navDone = 0;
      for (var j = 0; j < navItems.length; j++) {
        var li = navItems[j];
        var tags = (li.getAttribute("data-tracks") || "").split(/\s+/);
        var chHtml = li.getAttribute("data-ch-html") || "";
        var inTrack = isFull || (trackSet ? Boolean(chHtml && trackSet[chHtml]) : (tags.indexOf(normTrack) !== -1 || tags.indexOf(activePillId) !== -1));
        li.classList.toggle("is-track-dim", !inTrack);
        var isDone = Boolean(chHtml && donePages.indexOf(chHtml) !== -1);
        li.classList.toggle("is-visited", isDone);
        if (inTrack) {
          navTotal += 1;
          if (isDone) navDone += 1;
        }
      }

      var total = trackChapters ? trackChapters.length : navTotal;
      var done = 0;
      if (trackChapters) {
        for (var c = 0; c < trackChapters.length; c++) {
          if (donePages.indexOf(trackChapters[c]) !== -1) done += 1;
        }
      } else {
        done = navDone;
      }
      var pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
      if (progFill) progFill.style.width = pct + "%";
      if (progText) {
        progText.textContent = isEn
          ? ("Progress: " + done + " / " + total + " (" + pct + "%)")
          : ("已读进度：" + done + " / " + total + "（" + pct + "%）");
      }
    }

    applySidebarTrack(resolveSavedTrack(readProgress()));

    pills.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var pillId = btn.getAttribute("data-sidebar-track") || "all";
        var canonicalId = pillToCanonicalId(pillId);
        writeProgress({ track: canonicalId, activeTrack: canonicalId });
        applySidebarTrack(canonicalId);
      });
    });

    window.addEventListener("omni:progress-change", function (ev) {
      if (ev && ev.detail && ev.detail.source === "v2-enhancer") return;
      applySidebarTrack(resolveSavedTrack(readProgress()));
    });
    window.addEventListener("storage", function (ev) {
      if (ev && ev.key && ev.key !== PROGRESS_KEY && ev.key !== TRACK_COMPAT_KEY) return;
      applySidebarTrack(resolveSavedTrack(readProgress()));
    });
  }

  /* Labs Hub Filter Chips & Micro-Toy Command Copy */
  var labFilterRow = document.getElementById("labs-filter-row");
  if (labFilterRow) {
    var filterBtns = Array.prototype.slice.call(labFilterRow.querySelectorAll("[data-lab-filter]"));
    var labCards = Array.prototype.slice.call(document.querySelectorAll("[data-lab-card]"));
    var labStatus = document.getElementById("labs-filter-status");
    filterBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var key = btn.getAttribute("data-lab-filter") || "all";
        filterBtns.forEach(function (b) {
          var on = b === btn;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-pressed", on ? "true" : "false");
        });
        var shown = 0;
        labCards.forEach(function (card) {
          var tags = (card.getAttribute("data-lab-tags") || "").split(/\s+/);
          var match = key === "all" || tags.indexOf(key) !== -1;
          card.hidden = !match;
          if (match) shown += 1;
        });
        if (labStatus) {
          labStatus.textContent = isEn
            ? ("Showing " + shown + " / " + labCards.length + " interactive tools")
            : ("当前显示 " + shown + " / " + labCards.length + " 枚交互浏览器工具");
        }
      });
    });
  }

  var copyBtns = Array.prototype.slice.call(document.querySelectorAll("[data-copy-cmd]"));
  copyBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var cmd = btn.getAttribute("data-copy-cmd") || "";
      if (!cmd) return;
      var orig = btn.textContent;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(cmd).then(function () {
          btn.textContent = isEn ? "Copied" : "已复制";
          setTimeout(function () { btn.textContent = orig; }, 1300);
        }, function () {});
      }
    });
  });
})();
