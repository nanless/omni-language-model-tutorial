(() => {
  "use strict";

  const PROGRESS_KEY = "omni_progress_v1";
  const TRACK_COMPAT_KEY = "omni_guided_track";
  const RELEASES_FALLBACK_URL =
    "https://github.com/nanless/omni-language-model-tutorial/releases/latest";

  /* ---------------- Dynamic SSOT Counts & Track Resolution ---------------- */

  function readNestedValue(obj, dottedPath) {
    if (!obj || typeof obj !== "object" || !dottedPath) return undefined;
    if (Object.prototype.hasOwnProperty.call(obj, dottedPath)) {
      return obj[dottedPath];
    }
    const parts = String(dottedPath).split(".");
    let cur = obj;
    for (let i = 0; i < parts.length; i += 1) {
      if (!cur || typeof cur !== "object" || !Object.prototype.hasOwnProperty.call(cur, parts[i])) {
        return undefined;
      }
      cur = cur[parts[i]];
    }
    return cur;
  }

  function resolveSsotCount(key) {
    const ssot = window.OMNI_COUNTS_SSOT;
    const pdfManifest = window.OMNI_PDF_MANIFEST;
    if (key === "pdf_volumes_count" && pdfManifest && Array.isArray(pdfManifest.volumes)) {
      const enVols = pdfManifest.volumes.filter(
        (v) => v && v.lang === "en" && v.role !== "compat_default"
      );
      if (enVols.length > 0) return enVols.length;
    }
    if (!ssot || typeof ssot !== "object") return undefined;

    const aliasMap = {
      chapters_total: ["documents.chapters_en", "chapters_total", "chapters_en"],
      exercise_books_total: ["documents.exercise_books_en", "exercise_books_total"],
      exercises_total: ["exercises.registered_textbook_exercises", "exercises_total"],
      research_handbooks_total: ["documents.research_handbooks_en", "research_handbooks_total"],
      svg_pairs_total: ["figures.bilingual_svg_pairs", "svg_pairs_total"],
      svg_arch_pairs_total: ["figures.bilingual_svg_arch_pairs", "svg_arch_pairs_total"],
      active_labs_total: ["interactive_tools.active_browser_tools", "active_labs_total"],
      micro_toys_total: ["code_and_workshops.micro_toys", "micro_toys_total"],
      workshops_total: ["code_and_workshops.workshops", "workshops_total"],
      datasets_benchmarks_active: [
        "upstream_and_data.datasets_benchmarks_active_total",
        "datasets_benchmarks_active",
      ],
      upstream_locked_repos: ["upstream_and_data.upstream_locked_repos", "upstream_locked_repos"],
      architecture_exhibits: ["figures.architecture_exhibits", "architectures.exhibits_total", "architecture_exhibits_total", "architecture_exhibits"],
      architecture_exhibits_total: ["figures.architecture_exhibits", "architectures.exhibits_total", "architecture_exhibits_total", "architecture_exhibits"],
    };

    const candidates = aliasMap[key] ? [key, ...aliasMap[key]] : [key];
    for (let i = 0; i < candidates.length; i += 1) {
      const val = readNestedValue(ssot, candidates[i]);
      if (typeof val === "number" && Number.isFinite(val)) return val;
    }
    return undefined;
  }

  function hydrateSsotCounts() {
    if (!window.OMNI_COUNTS_SSOT && !window.OMNI_PDF_MANIFEST) return;
    document.querySelectorAll("[data-ssot-count]").forEach((el) => {
      const key = el.getAttribute("data-ssot-count");
      if (!key) return;
      const val = resolveSsotCount(key);
      if (typeof val === "number" && Number.isFinite(val)) {
        el.textContent = String(val);
      }
    });
  }

  function normalizeDynamicTracks(raw) {
    if (!raw || typeof raw !== "object") return null;
    const out = {};
    let count = 0;
    const entries = Array.isArray(raw)
      ? raw.map((item) => [item && item.id, item])
      : Object.keys(raw).map((k) => [k, raw[k]]);

    for (let i = 0; i < entries.length; i += 1) {
      const key = entries[i][0];
      const item = entries[i][1];
      if (!item || typeof item !== "object") continue;
      const id = String(item.id || key || "").trim();
      const rawStops = Array.isArray(item.stops)
        ? item.stops
        : Array.isArray(item.chapters)
          ? item.chapters
          : [];
      if (!id || rawStops.length === 0) continue;
      const stops = rawStops.map(String);
      const entry =
        typeof item.entry === "string" && item.entry.trim()
          ? item.entry.trim()
          : stops[0] || "00a_quickstart.html";
      const label =
        item.labelEn ||
        item.label_en ||
        item.label ||
        item.shortEn ||
        item.short_en ||
        id;
      out[id] = { id, label: String(label), entry, stops };
      count += 1;
    }
    return count > 0 ? out : null;
  }

  function buildFallbackTracks(totalChapters) {
    const researchCount =
      typeof totalChapters === "number" && totalChapters > 0 ? totalChapters : 44;
    return {
      zero_ramp: {
        id: "zero_ramp",
        label: "Zero-Prerequisite Ramp (3.5 h)",
        entry: "00_overview.html",
        stops: [
          "00_overview.html",
          "00a_quickstart.html",
          "00b_sound-io-and-spectrograms.html",
          "00c_audio-llm-interfaces-metrics.html",
        ],
      },
      llm_builder: {
        id: "llm_builder",
        label: "LLM / Backend Builder (3 Days)",
        entry: "00c_audio-llm-interfaces-metrics.html",
        stops: [
          "00c_audio-llm-interfaces-metrics.html",
          "06_streaming-asr-core-algorithms.html",
          "07_flagship-asr-architectures.html",
          "17_pluggable-speech-output-codecs.html",
          "18_full-duplex-16step-webrtc-svad.html",
          "19_full-duplex-parallel-tdm-continuous.html",
          "20_full-duplex-bypass-ssm-frontiers.html",
          "21_voice-agents-frameworks-edge-cases.html",
          "22_streaming-serving-quant-rollback.html",
        ],
      },
      tech_lead: {
        id: "tech_lead",
        label: "Tech Lead & Production (2 Days)",
        entry: "00a_quickstart.html",
        stops: [
          "00a_quickstart.html",
          "24_multimodal-sft-offline-preference.html",
          "27_audio-llm-safety-guardrails.html",
          "28_forgery-localization-watermarks.html",
          "31_eval-principles-anti-shortcuts.html",
          "ecosystem.html",
        ],
      },
      full_research: {
        id: "full_research",
        label: `Full Research Edition (${researchCount} chapters)`,
        entry: "00_overview.html",
        stops: [
          "00_overview.html",
          "00a_quickstart.html",
          "00b_sound-io-and-spectrograms.html",
          "00c_audio-llm-interfaces-metrics.html",
          "01_problem-definition.html",
          "02_audio-io-physics-classical-features.html",
          "03_front-end-enhancement-aec-kws-vad.html",
          "04_continuous-audio-encoders-alignment.html",
          "05_self-supervised-speech-audio-ssl.html",
          "06_streaming-asr-core-algorithms.html",
          "07_flagship-asr-architectures.html",
          "08_asr-engineering-alignment-and-st.html",
          "09_speaker-diarization-tse-avsr.html",
          "10_general-audio-sed-music-lalm.html",
          "11_paralinguistics-emotion-asa.html",
          "12_omni-backbone-tmrope-deltanet.html",
          "13_omni-thinker-architectures-part1.html",
          "14_omni-thinker-architectures-part2.html",
          "15_acoustic-reasoning-long-memory.html",
          "16_mechanistic-interp-audiosae-steer.html",
          "17_pluggable-speech-output-codecs.html",
          "18_full-duplex-16step-webrtc-svad.html",
          "19_full-duplex-parallel-tdm-continuous.html",
          "20_full-duplex-bypass-ssm-frontiers.html",
          "21_voice-agents-frameworks-edge-cases.html",
          "22_streaming-serving-quant-rollback.html",
          "23_data-pipelines-omni-pretraining.html",
          "24_multimodal-sft-offline-preference.html",
          "25_audio-online-rl-optimizers.html",
          "26_audio-online-rl-domains.html",
          "27_audio-llm-safety-guardrails.html",
          "28_forgery-localization-watermarks.html",
          "29_corpora-asr-dialects-speaker.html",
          "30_corpora-understanding-annotations.html",
          "31_eval-principles-anti-shortcuts.html",
          "32_benchmarks-tracks-1-2-cases.html",
          "33_benchmarks-tracks-3-5-cases.html",
          "34_benchmarks-tracks-6-7-hardcases.html",
          "35_elective-modern-acoustic-generation.html",
          "36_elective-music-sfx-av-separation.html",
          "37_elective-spatial-arrays-avatars-embodied.html",
          "38_appendix-symbols-math.html",
          "39_appendix-triage-and-review.html",
          "40_appendix-advanced-math.html",
        ],
      },
    };
  }

  function resolveTotalChapters(tracksMap) {
    const ssotCount = resolveSsotCount("documents.chapters_en");
    if (typeof ssotCount === "number" && ssotCount > 0) return ssotCount;
    if (window.OMNI_CHAPTER_TITLES && typeof window.OMNI_CHAPTER_TITLES === "object") {
      const n = Object.keys(window.OMNI_CHAPTER_TITLES).length;
      if (n > 0) return n;
    }
    if (tracksMap && typeof tracksMap === "object") {
      let maxStops = 0;
      Object.keys(tracksMap).forEach((k) => {
        const len = tracksMap[k] && Array.isArray(tracksMap[k].stops) ? tracksMap[k].stops.length : 0;
        if (len > maxStops) maxStops = len;
      });
      if (maxStops > 0) return maxStops;
    }
    const countNode = document.querySelector('[data-ssot-count="documents.chapters_en"]');
    if (countNode) {
      const parsed = parseInt((countNode.textContent || "").trim(), 10);
      if (Number.isFinite(parsed) && parsed > 0) return parsed;
    }
    return 44;
  }

  const HAS_DYNAMIC_TRACKS = Boolean(normalizeDynamicTracks(window.OMNI_SITE_TRACKS));
  const TRACKS =
    normalizeDynamicTracks(window.OMNI_SITE_TRACKS) ||
    buildFallbackTracks(resolveTotalChapters(null));

  const TRACK_ALIASES = {
    sprint: "tech_lead",
    weekend: "tech_lead",
    builder: "llm_builder",
    agent: "llm_builder",
    research: "full_research",
    all: "full_research",
    zero_ramp: "zero_ramp",
    llm_builder: "llm_builder",
    tech_lead: "tech_lead",
    full_research: "full_research",
  };

  const TRACK_V2_FALLBACK = {
    tech_lead: "weekend",
    sprint: "weekend",
    llm_builder: "agent",
    builder: "agent",
    zero_ramp: "agent",
    full_research: "research",
    all: "research",
  };

  function findTrack(trackId) {
    const clean = String(trackId || "").toLowerCase().trim();
    if (!clean) return null;
    if (TRACKS[clean]) return TRACKS[clean];
    const alt = TRACK_ALIASES[clean];
    if (alt && TRACKS[alt]) return TRACKS[alt];
    const v2Alt = TRACK_V2_FALLBACK[clean];
    if (v2Alt && TRACKS[v2Alt]) return TRACKS[v2Alt];
    return null;
  }

  hydrateSsotCounts();

  function redirectMovedOverviewHash() {
    if (document.body.classList.contains("course-page")) {
      const h = (window.location.hash || "").slice(1);
      if (/^(?:sec-[1-5]|omni-mini-14d|audio-assets)$/i.test(h)) {
        window.location.replace("00_overview.html#" + encodeURIComponent(h));
      }
    }
  }
  redirectMovedOverviewHash();
  window.addEventListener("hashchange", redirectMovedOverviewHash);

  if (!window.OmniSite) {
    const peer = document.querySelector(".course-lang, .topnav-lang");
    if (peer) {
      const rawHref = peer.getAttribute("href");
      if (rawHref && !rawHref.startsWith("#")) {
        const sharedAnchors = new Set([
          "course-home",
          "course-tracks",
          "course-play",
          "course-workbenches",
          "course-workshops",
          "course-roadmap",
          "course-pdfs",
        ]);
        const keepPos = () => {
          const anchor = location.hash.slice(1);
          const base = rawHref.split("#", 1)[0];
          peer.setAttribute(
            "href",
            sharedAnchors.has(anchor) ? `${base}#${encodeURIComponent(anchor)}` : base
          );
        };
        keepPos();
        window.addEventListener("hashchange", keepPos);
      }
    }
  }

  const themeBtn = document.querySelector("[data-course-theme-toggle]");
  if (themeBtn) {
    const THEME_KEY = "omni_tutorial_theme";
    const resolveTheme = () => {
      try {
        const saved = localStorage.getItem(THEME_KEY);
        if (saved === "dark" || saved === "light") return saved;
      } catch (_e) {}
      const cur = document.documentElement.dataset.theme;
      if (cur === "dark" || cur === "light") return cur;
      return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
        ? "dark"
        : "light";
    };
    const syncTheme = (next) => {
      const dark = next === "dark";
      document.documentElement.dataset.theme = dark ? "dark" : "light";
      themeBtn.setAttribute("aria-pressed", String(dark));
      themeBtn.textContent = dark ? "Light" : "Dark";
    };
    syncTheme(resolveTheme());
    themeBtn.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch (_e) {}
      syncTheme(next);
    });
  }

  /* Standalone portable page content zoom */
  const zoomResetBtn = document.querySelector("[data-course-zoom-reset]");
  if (zoomResetBtn && !document.body.classList.contains("course-page")) {
    const ZOOM_KEY = "omni_content_zoom";
    const ZOOM_LEVELS = [70, 80, 90, 100, 110, 120, 130, 140, 150];
    const normZoom = (val) => {
      const n = parseInt(String(val == null ? "" : val), 10);
      if (!Number.isFinite(n)) return 100;
      const clamped = Math.max(70, Math.min(150, n));
      return ZOOM_LEVELS.reduce((a, b) => (Math.abs(b - clamped) < Math.abs(a - clamped) ? b : a), 100);
    };
    const readZoom = () => {
      if (document.documentElement.dataset.contentZoom) {
        return normZoom(document.documentElement.dataset.contentZoom);
      }
      try {
        const saved = localStorage.getItem(ZOOM_KEY);
        if (saved) return normZoom(saved);
      } catch (_e) {}
      return 100;
    };
    const applyPortableZoom = (pct, persist) => {
      const z = normZoom(pct);
      const r = document.documentElement;
      if (z === 100) {
        delete r.dataset.contentZoom;
        r.style.removeProperty("--omni-content-zoom");
      } else {
        r.dataset.contentZoom = String(z);
        r.style.setProperty("--omni-content-zoom", String(z / 100));
      }
      if (persist) {
        try {
          if (z === 100) localStorage.removeItem(ZOOM_KEY);
          else localStorage.setItem(ZOOM_KEY, String(z));
        } catch (_e) {}
      }
      zoomResetBtn.textContent = z + "%";
      zoomResetBtn.setAttribute("aria-label", "Content zoom " + z + "%, click to reset to 100%");
      document.querySelectorAll("[data-course-zoom-step]").forEach((btn) => {
        const s = parseInt(btn.getAttribute("data-course-zoom-step") || "0", 10);
        btn.disabled = (s < 0 && z <= 70) || (s > 0 && z >= 150);
      });
    };
    applyPortableZoom(readZoom(), false);
    document.querySelectorAll("[data-course-zoom-step]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const step = parseInt(btn.getAttribute("data-course-zoom-step") || "0", 10);
        const cur = readZoom();
        const idx = Math.max(0, Math.min(ZOOM_LEVELS.length - 1, ZOOM_LEVELS.indexOf(cur) + (step > 0 ? 1 : -1)));
        applyPortableZoom(ZOOM_LEVELS[idx], true);
      });
    });
    zoomResetBtn.addEventListener("click", () => applyPortableZoom(100, true));
    document.addEventListener("keydown", (e) => {
      if (!e.altKey || e.ctrlKey || e.metaKey) return;
      const t = e.target;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
      if (e.key === "=" || e.key === "+") {
        e.preventDefault();
        const idx = Math.min(ZOOM_LEVELS.length - 1, ZOOM_LEVELS.indexOf(readZoom()) + 1);
        applyPortableZoom(ZOOM_LEVELS[idx], true);
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        const idx = Math.max(0, ZOOM_LEVELS.indexOf(readZoom()) - 1);
        applyPortableZoom(ZOOM_LEVELS[idx], true);
      } else if (e.key === "0") {
        e.preventDefault();
        applyPortableZoom(100, true);
      }
    });
  }

  const hookTabs = [...document.querySelectorAll("[data-hook-tab]")];
  const hookPanels = [...document.querySelectorAll("[data-hook-panel]")];
  for (const tab of hookTabs) {
    tab.addEventListener("click", () => {
      const target = tab.dataset.hookTab;
      for (const t of hookTabs) {
        const active = t.dataset.hookTab === target;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", String(active));
      }
      for (const p of hookPanels) {
        const show = p.dataset.hookPanel === target;
        p.hidden = !show;
        if (!show) {
          p.querySelectorAll("audio").forEach((a) => {
            if (!a.paused) a.pause();
          });
        }
      }
    });
  }

  const duplexBtns = [...document.querySelectorAll("[data-duplex-mode]")];
  const duplexBars = document.querySelector("[data-duplex-bars]");
  const duplexNote = document.getElementById("course-duplex-note");
  const duplexNotes = {
    duplex:
      "Native full-duplex streams 12.5 Hz dual channels simultaneously, replying in 320 ms — close to natural ~200 ms human turn-taking.",
    cascade:
      "A classic 3-stage cascade stacks VAD (300) + ASR (200) + LLM (350) + TTS (220) + network (80) = 1,150 ms of dead air.",
    bargein:
      "A 5-state controller stays in DUAL flow during brief backchannels and yields within 150-170 ms with exact played-ms KV rollback.",
  };
  for (const btn of duplexBtns) {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.duplexMode;
      if (!mode || !duplexNotes[mode]) return;
      for (const b of duplexBtns) {
        b.setAttribute("aria-pressed", String(b === btn));
      }
      if (duplexBars) duplexBars.dataset.duplexBars = mode;
      if (duplexNote) duplexNote.textContent = duplexNotes[mode];
    });
  }

  function readProgress() {
    try {
      const raw = localStorage.getItem(PROGRESS_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : null;
    } catch (_e) {
      return null;
    }
  }

  function mergeUniqueStrings(lists) {
    const out = [];
    const seen = Object.create(null);
    for (let i = 0; i < lists.length; i += 1) {
      const cand = lists[i];
      if (Array.isArray(cand)) {
        for (let j = 0; j < cand.length; j += 1) {
          const item = String(cand[j] || "").trim();
          if (item && !seen[item]) {
            seen[item] = true;
            out.push(item);
          }
        }
      } else if (cand && typeof cand === "object") {
        Object.keys(cand).forEach((k) => {
          const item = String(k || "").trim();
          if (cand[k] && item && !seen[item]) {
            seen[item] = true;
            out.push(item);
          }
        });
      }
    }
    return out;
  }

  function resolveChapterLabel(pageKey) {
    const titles = window.OMNI_CHAPTER_TITLES;
    if (titles && typeof titles === "object" && titles[pageKey]) {
      const rec = titles[pageKey];
      if (typeof rec === "string") return rec;
      if (rec && typeof rec === "object") return rec.en || rec.zh || pageKey;
    }
    return "";
  }

  function writeProgress(patch) {
    const prev = readProgress() || {};
    const next = Object.assign({ version: 1 }, prev, patch || {});
    const rawTrack =
      (patch && (patch.track || patch.activeTrack)) ||
      prev.track ||
      prev.activeTrack ||
      "";
    const resolvedTrack = findTrack(rawTrack);
    if (resolvedTrack) {
      next.track = resolvedTrack.id;
      next.activeTrack = resolvedTrack.id;
      next.trackStops = resolvedTrack.stops.slice();
    }
    const completed = mergeUniqueStrings([
      prev.completedChapters,
      prev.completed,
      patch && patch.completedChapters,
      patch && patch.completed,
    ]);
    const visited = mergeUniqueStrings([prev.visited, patch && patch.visited, completed]);
    next.completed = completed;
    next.completedChapters = completed;
    next.visited = visited;

    const lastPage =
      (patch && patch.lastPage) ||
      (patch && patch.lastVisited && patch.lastVisited.page) ||
      next.lastPage ||
      (next.lastVisited && next.lastVisited.page) ||
      "";
    const lastTitle =
      (patch && patch.lastTitle) ||
      (patch && patch.lastVisited && patch.lastVisited.title) ||
      next.lastTitle ||
      (next.lastVisited && next.lastVisited.title) ||
      (lastPage ? resolveChapterLabel(lastPage) : "");
    if (lastPage) {
      next.lastPage = lastPage;
      if (lastTitle) next.lastTitle = lastTitle;
      const prevLv = prev.lastVisited && typeof prev.lastVisited === "object" ? prev.lastVisited : null;
      const keepScroll =
        prevLv && prevLv.page === lastPage && typeof prevLv.scrollPct === "number"
          ? prevLv.scrollPct
          : 0;
      const patchScroll =
        patch && patch.lastVisited && typeof patch.lastVisited.scrollPct === "number"
          ? patch.lastVisited.scrollPct
          : keepScroll;
      next.lastVisited = {
        page: lastPage,
        title: lastTitle || lastPage,
        scrollPct: patchScroll,
        timestamp: Date.now(),
      };
    }
    next.updatedAt = Date.now();
    try {
      localStorage.setItem(PROGRESS_KEY, JSON.stringify(next));
      if (next.track) localStorage.setItem(TRACK_COMPAT_KEY, String(next.track));
    } catch (_e) {}
    try {
      window.dispatchEvent(
        new CustomEvent("omni:progress-change", {
          detail: { source: "home-js", track: next.track || "" },
        })
      );
    } catch (_e) {}
    return next;
  }

  function extractVisitedList(prog) {
    if (!prog || typeof prog !== "object") return [];
    return mergeUniqueStrings([
      prog.completedChapters,
      prog.visited,
      prog.completed,
      prog.pages,
      prog.chapters,
    ]);
  }

  function renderResumeBar() {
    const bar = document.getElementById("course-resume-bar");
    if (!bar) return;
    const prog = readProgress();
    if (!prog) {
      bar.hidden = true;
      return;
    }
    const visited = extractVisitedList(prog);
    let compatTrack = "";
    try {
      compatTrack = localStorage.getItem(TRACK_COMPAT_KEY) || "";
    } catch (_e) {}
    const track = findTrack(prog.track || prog.activeTrack || compatTrack);
    const trackId = track ? track.id : "";
    const lastPage =
      (typeof prog.lastPage === "string" && prog.lastPage) ||
      (prog.lastVisited && typeof prog.lastVisited.page === "string" && prog.lastVisited.page) ||
      "";
    const lastTitle =
      (typeof prog.lastTitle === "string" && prog.lastTitle) ||
      (prog.lastVisited && typeof prog.lastVisited.title === "string" && prog.lastVisited.title) ||
      (lastPage ? resolveChapterLabel(lastPage) : "");
    if (!trackId && !lastPage && visited.length === 0) {
      bar.hidden = true;
      return;
    }

    const totalChapters = resolveTotalChapters(TRACKS);
    const total = track ? track.stops.length : totalChapters;
    const done = track
      ? track.stops.filter((s) => visited.includes(s)).length
      : Math.min(totalChapters, visited.length);
    const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;

    let nextHref = lastPage;
    if (!nextHref && track) {
      nextHref = track.stops.find((s) => !visited.includes(s)) || track.entry;
    }
    if (!nextHref) {
      const firstTrack = TRACKS.zero_ramp || TRACKS.tech_lead || TRACKS[Object.keys(TRACKS)[0]];
      nextHref = firstTrack ? firstTrack.entry : "00a_quickstart.html";
    }

    const pillEl = document.getElementById("course-resume-track");
    const titleEl = document.getElementById("course-resume-title");
    const metaEl = document.getElementById("course-resume-meta");
    const fillEl = document.getElementById("course-resume-fill");
    const linkEl = document.getElementById("course-resume-link");

    if (pillEl) pillEl.textContent = track ? track.label : "Continue Study";
    if (titleEl) {
      titleEl.textContent = lastTitle
        ? `Last visited: ${lastTitle}`
        : track
          ? `Active track: ${track.label}`
          : "Welcome back — resume your reading";
    }
    if (metaEl) {
      metaEl.textContent = track
        ? `${done} / ${total} track stops completed (${pct}%)`
        : `${done} / ${total} chapters read (${pct}%)`;
    }
    if (fillEl) fillEl.style.width = `${pct}%`;
    if (linkEl) linkEl.setAttribute("href", nextHref);

    bar.hidden = false;

    document.querySelectorAll("[data-track-card]").forEach((card) => {
      const cid = card.dataset.trackCard;
      const cardTrack = cid ? findTrack(cid) : null;
      const active = Boolean(trackId) && (cid === trackId || (cardTrack && cardTrack.id === trackId));
      card.classList.toggle("is-active-track", Boolean(active));
    });
  }

  renderResumeBar();
  window.addEventListener("omni:progress-change", (ev) => {
    if (ev && ev.detail && ev.detail.source === "home-js") return;
    renderResumeBar();
  });
  window.addEventListener("storage", (ev) => {
    if (ev && ev.key && ev.key !== PROGRESS_KEY && ev.key !== TRACK_COMPAT_KEY) return;
    renderResumeBar();
  });

  const scrollTracksBtn = document.querySelector("[data-scroll-tracks]");
  if (scrollTracksBtn) {
    scrollTracksBtn.addEventListener("click", () => {
      const target = document.getElementById("course-tracks");
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  document.querySelectorAll("[data-start-track]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tid = btn.dataset.startTrack;
      const track = findTrack(tid);
      const entry =
        (HAS_DYNAMIC_TRACKS && track ? track.entry : btn.dataset.trackEntry) ||
        (track ? track.entry : "00a_quickstart.html");
      if (track) {
        const entryTitle = resolveChapterLabel(entry) || track.label;
        writeProgress({
          track: track.id,
          activeTrack: track.id,
          trackStops: track.stops,
          lastPage: entry,
          lastTitle: entryTitle,
          lastVisited: {
            page: entry,
            title: entryTitle,
            scrollPct: 0,
            timestamp: Date.now(),
          },
        });
      }
      window.location.href = entry;
    });
  });

  /* ---------------- Three-Tier PDF Download & Copy Command Hydration ---------------- */

  function copyTextToClipboard(text) {
    const clean = String(text || "").trim();
    if (!clean) return Promise.resolve(false);
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      return navigator.clipboard.writeText(clean).then(
        () => true,
        () => fallbackCopyText(clean)
      );
    }
    return Promise.resolve(fallbackCopyText(clean));
  }

  function fallbackCopyText(text) {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "readonly");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      ta.style.pointerEvents = "none";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return Boolean(ok);
    } catch (_e) {
      return false;
    }
  }

  function flashButtonLabel(btn, successText, failText) {
    if (!btn) return;
    if (!btn.dataset.origLabel) {
      btn.dataset.origLabel = btn.textContent || "";
    }
    const orig = btn.dataset.origLabel;
    btn.textContent = successText;
    if (btn._copyTimer) window.clearTimeout(btn._copyTimer);
    btn._copyTimer = window.setTimeout(() => {
      btn.textContent = orig;
      btn._copyTimer = null;
    }, 1800);
    if (failText && successText === failText) {
      btn.setAttribute("aria-label", failText);
    }
  }

  function shortVolumeKey(entry) {
    const raw = String((entry && (entry.volume || entry.id)) || "").trim();
    const m = raw.match(/vol(\d+)/i);
    if (m) return `vol${m[1]}`;
    return raw || "vol0";
  }

  function formatMiB(bytes) {
    if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes <= 0) return "";
    return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  }

  function resolvePdfHref(entry, mode) {
    const remoteUrl =
      entry &&
      [entry.release_url, entry.download_url, entry.url].find(
        (u) => typeof u === "string" && /^https?:\/\//i.test(u.trim())
      );
    if (remoteUrl) {
      return { href: remoteUrl.trim(), external: true };
    }
    if (mode === "release-manifest") {
      return { href: RELEASES_FALLBACK_URL, external: true };
    }
    if (entry && typeof entry.path === "string" && entry.path.trim()) {
      const p = entry.path.trim().replace(/^\/+/, "");
      return { href: `../${p}`, external: false };
    }
    if (entry && typeof entry.file === "string" && entry.file.trim()) {
      return { href: `../dist/${entry.file.trim()}`, external: false };
    }
    return { href: RELEASES_FALLBACK_URL, external: true };
  }

  function partitionVolumesIntoTiers(volumes) {
    const list = volumes.slice();
    const hasVol0 = list.some((v) => shortVolumeKey(v) === "vol0");
    if (hasVol0 || list.length > 3) {
      const tier1 = [];
      const tier2 = [];
      const tier3 = [];
      for (let i = 0; i < list.length; i += 1) {
        const key = shortVolumeKey(list[i]);
        const m = key.match(/^vol(\d+)$/);
        const num = m ? parseInt(m[1], 10) : i;
        if (num === 0) tier1.push(list[i]);
        else if (num >= 1 && num <= 5) tier2.push(list[i]);
        else tier3.push(list[i]);
      }
      return { tier1, tier2, tier3 };
    }
    return {
      tier1: list.slice(0, 1),
      tier2: list.slice(1, 2),
      tier3: list.slice(2),
    };
  }

  function createPdfCard(entry, lang, mode, selectedVols, onSelectionChange) {
    const volKey = shortVolumeKey(entry);
    const card = document.createElement("article");
    card.className = "course-stage-card";

    const head = document.createElement("div");
    head.style.display = "flex";
    head.style.flexWrap = "wrap";
    head.style.justifyContent = "space-between";
    head.style.alignItems = "center";
    head.style.gap = "6px";

    const badge = document.createElement("span");
    badge.className = "course-stage-num";
    badge.textContent = volKey.toUpperCase();
    head.appendChild(badge);

    const metaParts = [];
    if (typeof entry.pages === "number" && Number.isFinite(entry.pages) && entry.pages > 0) {
      metaParts.push(`${entry.pages} pages`);
    }
    const mib = formatMiB(entry.bytes);
    if (mib) metaParts.push(mib);
    if (typeof entry.source_digest === "string" && entry.source_digest.trim()) {
      metaParts.push(`Digest ${entry.source_digest.trim().slice(0, 8)}`);
    }
    if (metaParts.length > 0) {
      const meta = document.createElement("span");
      meta.className = "course-hook-metric";
      meta.textContent = metaParts.join(" · ");
      head.appendChild(meta);
    }
    card.appendChild(head);

    const h3 = document.createElement("h3");
    const rawTitle = String(entry.title || entry.file || volKey);
    const shortTitle = rawTitle.includes(" — ") ? rawTitle.split(" — ").slice(1).join(" — ") : rawTitle;
    h3.textContent = shortTitle;
    card.appendChild(h3);

    const actions = document.createElement("div");
    actions.className = "course-stage-links";

    const target = resolvePdfHref(entry, mode);
    const dlLink = document.createElement("a");
    dlLink.setAttribute("href", target.href);
    if (target.external) {
      dlLink.setAttribute("target", "_blank");
      dlLink.setAttribute("rel", "noopener noreferrer");
    }
    dlLink.textContent = target.external ? "Download on Releases ↗" : "Download PDF →";
    actions.appendChild(dlLink);

    const cmdBtn = document.createElement("button");
    cmdBtn.type = "button";
    cmdBtn.className = "course-resume-switch";
    cmdBtn.style.padding = "2px 9px";
    cmdBtn.style.fontSize = ".76rem";
    cmdBtn.textContent = "Copy CLI cmd";
    cmdBtn.addEventListener("click", () => {
      const cmd = `python3 scripts/download_pdfs.py --vol ${volKey} --lang ${lang}`;
      copyTextToClipboard(cmd).then((ok) => {
        flashButtonLabel(cmdBtn, ok ? "Copied ✓" : "Copy manually", "Copy manually");
      });
    });
    actions.appendChild(cmdBtn);

    const pickLabel = document.createElement("label");
    pickLabel.style.display = "inline-flex";
    pickLabel.style.alignItems = "center";
    pickLabel.style.gap = "4px";
    pickLabel.style.fontSize = ".76rem";
    pickLabel.style.color = "var(--quiet)";
    pickLabel.style.cursor = "pointer";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = selectedVols.has(volKey);
    checkbox.setAttribute("aria-label", `Add ${volKey} to batch download command`);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) selectedVols.add(volKey);
      else selectedVols.delete(volKey);
      onSelectionChange();
    });
    pickLabel.appendChild(checkbox);
    pickLabel.appendChild(document.createTextNode("Add to CLI"));
    actions.appendChild(pickLabel);

    card.appendChild(actions);
    return card;
  }

  function initPdfDownloadZone() {
    const cliCode = document.getElementById("pdf-cli-code");
    const tiersRoot = document.getElementById("pdf-tiers-root");
    const langBtns = [...document.querySelectorAll("[data-pdf-lang]")];
    const allCmdBtn = document.querySelector("[data-pdf-cmd-all]");
    const copyBtns = [...document.querySelectorAll("[data-copy-target]")];

    if (!cliCode && !tiersRoot && langBtns.length === 0 && copyBtns.length === 0) {
      return;
    }

    let activeLang = (tiersRoot && tiersRoot.dataset.lang) || "en";
    const selectedVols = new Set();

    function getDefaultVolForManifest() {
      const manifest = window.OMNI_PDF_MANIFEST;
      if (manifest && Array.isArray(manifest.volumes)) {
        const vols = manifest.volumes.filter(
          (v) => v && v.lang === activeLang && v.role !== "compat_default"
        );
        if (vols.length > 0) return shortVolumeKey(vols[0]);
      }
      return "vol0";
    }

    function updateCliCommand() {
      if (!cliCode) return;
      const volsList = selectedVols.size > 0 ? [...selectedVols] : [getDefaultVolForManifest()];
      cliCode.textContent = `python3 scripts/download_pdfs.py --vol ${volsList.join(",")} --lang ${activeLang}`;
    }

    function renderPdfTiersFromManifest() {
      if (!tiersRoot) return;
      const manifest = window.OMNI_PDF_MANIFEST;
      if (!manifest || !Array.isArray(manifest.volumes)) return;

      const filtered = manifest.volumes.filter(
        (v) => v && v.lang === activeLang && v.role !== "compat_default"
      );
      if (filtered.length === 0) return;

      const mode = String(manifest.mode || "local");
      const { tier1, tier2, tier3 } = partitionVolumesIntoTiers(filtered);
      while (tiersRoot.firstChild) tiersRoot.removeChild(tiersRoot.firstChild);

      if (tier1.length > 0) {
        const g1 = document.createElement("div");
        g1.className = "course-play-grid";
        tier1.forEach((v) =>
          g1.appendChild(createPdfCard(v, activeLang, mode, selectedVols, updateCliCommand))
        );
        tiersRoot.appendChild(g1);
      }

      if (tier2.length > 0) {
        const g2 = document.createElement("div");
        g2.className = "course-play-grid";
        g2.style.marginTop = "12px";
        tier2.forEach((v) =>
          g2.appendChild(createPdfCard(v, activeLang, mode, selectedVols, updateCliCommand))
        );
        tiersRoot.appendChild(g2);
      }

      if (tier3.length > 0) {
        const details = document.createElement("details");
        details.style.marginTop = "12px";
        details.style.background = "var(--card)";
        details.style.border = "1px solid var(--line)";
        details.style.borderRadius = "10px";
        details.style.padding = "12px 16px";

        const summary = document.createElement("summary");
        summary.style.cursor = "pointer";
        summary.style.fontWeight = "700";
        summary.style.fontSize = ".9rem";
        summary.style.color = "var(--ink)";
        summary.textContent = `Show additional reference & workbook volumes (${tier3.length})`;
        details.appendChild(summary);

        const g3 = document.createElement("div");
        g3.className = "course-play-grid";
        g3.style.marginTop = "12px";
        tier3.forEach((v) =>
          g3.appendChild(createPdfCard(v, activeLang, mode, selectedVols, updateCliCommand))
        );
        details.appendChild(g3);
        tiersRoot.appendChild(details);
      }
    }

    for (const btn of copyBtns) {
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute("data-copy-target");
        const targetEl = targetId ? document.getElementById(targetId) : null;
        const text = targetEl ? targetEl.textContent : "";
        copyTextToClipboard(text).then((ok) => {
          flashButtonLabel(btn, ok ? "Copied ✓" : "Copy manually", "Copy manually");
        });
      });
    }

    if (allCmdBtn) {
      allCmdBtn.addEventListener("click", () => {
        const cmd = `python3 scripts/download_pdfs.py --all --lang ${activeLang}`;
        if (cliCode) cliCode.textContent = cmd;
        copyTextToClipboard(cmd).then((ok) => {
          flashButtonLabel(allCmdBtn, ok ? "Copied full-set cmd ✓" : "Copy manually", "Copy manually");
        });
      });
    }

    for (const btn of langBtns) {
      btn.addEventListener("click", () => {
        const nextLang = btn.dataset.pdfLang;
        if (nextLang !== "zh" && nextLang !== "en") return;
        activeLang = nextLang;
        selectedVols.clear();
        for (const b of langBtns) {
          const on = b.dataset.pdfLang === activeLang;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-pressed", String(on));
        }
        if (tiersRoot) tiersRoot.dataset.lang = activeLang;
        updateCliCommand();
        renderPdfTiersFromManifest();
      });
    }

    updateCliCommand();
    renderPdfTiersFromManifest();
  }

  initPdfDownloadZone();

  if (!window.__omniAudioExclusiveBound) {
    window.__omniAudioExclusiveBound = true;
    const clips = [...document.querySelectorAll(".course audio")];
    for (const clip of clips) {
      clip.addEventListener("play", () => {
        for (const other of clips) {
          if (other !== clip && !other.paused) other.pause();
        }
      });
    }
  }
})();
