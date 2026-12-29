/* Sidebar Track Filter, Progress Tracking (omni_progress_v1) & Labs Hub Filter */
(function () {
  "use strict";
  var PROGRESS_KEY = "omni_progress_v1";
  var TRACK_COMPAT_KEY = "omni_guided_track";
  var isEn = (document.documentElement.getAttribute("data-lang") || "").toLowerCase() === "en";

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

  function writeProgress(patch) {
    var next = Object.assign({}, readProgress(), patch, { updatedAt: new Date().toISOString() });
    try {
      localStorage.setItem(PROGRESS_KEY, JSON.stringify(next));
      if (next.track) localStorage.setItem(TRACK_COMPAT_KEY, String(next.track));
    } catch (_e) {}
    return next;
  }

  /* Record chapter/exercise/handbook visits cleanly (skip index.html so new visitors stay clean) */
  var pathName = (window.location.pathname || "").split("/").pop() || "";
  var isTrackablePage = /^(?:\d{2}[a-z]?_|ex\d{2}_)/.test(pathName) && pathName.endsWith(".html");
  if (isTrackablePage) {
    var cur = readProgress();
    var visited = Array.isArray(cur.visited) ? cur.visited.slice() : [];
    if (visited.indexOf(pathName) === -1) visited.push(pathName);
    var h1 = document.querySelector(".main h1");
    var pageTitle = h1 ? (h1.textContent || "").trim() : document.title;
    writeProgress({ visited: visited, lastPage: pathName, lastTitle: pageTitle });
  }

  /* Sidebar Track Filter & Progress Slot */
  var trackSlot = document.querySelector("[data-sidebar-track-slot]");
  if (trackSlot) {
    var pills = Array.prototype.slice.call(trackSlot.querySelectorAll("[data-sidebar-track]"));
    var progText = trackSlot.querySelector("[data-sidebar-progress-text]");
    var progFill = trackSlot.querySelector("[data-sidebar-progress-fill]");
    var navItems = Array.prototype.slice.call(document.querySelectorAll(".sidebar .nav-list li[data-ch-id]"));

    function applySidebarTrack(trackId) {
      var prog = readProgress();
      var visited = Array.isArray(prog.visited) ? prog.visited : [];
      var total = 0;
      var done = 0;
      for (var i = 0; i < pills.length; i++) {
        var active = pills[i].getAttribute("data-sidebar-track") === trackId;
        pills[i].classList.toggle("is-active", active);
        pills[i].setAttribute("aria-pressed", active ? "true" : "false");
      }
      for (var j = 0; j < navItems.length; j++) {
        var li = navItems[j];
        var tags = (li.getAttribute("data-tracks") || "").split(/\s+/);
        var chHtml = li.getAttribute("data-ch-html") || "";
        var inTrack = trackId === "all" || tags.indexOf(trackId) !== -1;
        li.classList.toggle("is-track-dim", !inTrack);
        var isDone = Boolean(chHtml && visited.indexOf(chHtml) !== -1);
        li.classList.toggle("is-visited", isDone);
        if (inTrack) {
          total += 1;
          if (isDone) done += 1;
        }
      }
      var pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
      if (progFill) progFill.style.width = pct + "%";
      if (progText) {
        progText.textContent = isEn
          ? ("Progress: " + done + " / " + total + " (" + pct + "%)")
          : ("已读进度：" + done + " / " + total + "（" + pct + "%）");
      }
    }

    var availableTrackIds = pills.map(function (b) {
      return b.getAttribute("data-sidebar-track") || "";
    });
    var TRACK_ALIAS_MAP = {
      weekend: "tech_lead",
      agent: "llm_builder",
      research: "full_research",
      tech_lead: "weekend",
      llm_builder: "agent",
      full_research: "research"
    };

    function normalizeSidebarTrack(rawId) {
      if (!rawId || rawId === "all") return "all";
      if (availableTrackIds.indexOf(rawId) !== -1) return rawId;
      var mapped = TRACK_ALIAS_MAP[rawId];
      if (mapped && availableTrackIds.indexOf(mapped) !== -1) return mapped;
      return "all";
    }

    var saved = readProgress();
    var rawTrack = (saved.track && /^(?:zero_ramp|llm_builder|tech_lead|full_research|weekend|agent|research)$/.test(saved.track)) ? saved.track : "all";
    var initialTrack = normalizeSidebarTrack(rawTrack);
    applySidebarTrack(initialTrack);

    pills.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var tid = btn.getAttribute("data-sidebar-track") || "all";
        if (tid !== "all") writeProgress({ track: tid });
        applySidebarTrack(tid);
      });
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
