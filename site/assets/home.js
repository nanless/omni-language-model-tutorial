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
      const zhVols = pdfManifest.volumes.filter(
        (v) => v && v.lang === "zh" && v.role !== "compat_default"
      );
      if (zhVols.length > 0) return zhVols.length;
    }
    if (!ssot || typeof ssot !== "object") return undefined;

    const aliasMap = {
      chapters_total: ["documents.chapters_zh", "chapters_total", "chapters_zh"],
      exercise_books_total: ["documents.exercise_books_zh", "exercise_books_total"],
      exercises_total: ["exercises.registered_textbook_exercises", "exercises_total"],
      research_handbooks_total: ["documents.research_handbooks_zh", "research_handbooks_total"],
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
        item.labelZh ||
        item.label_zh ||
        item.label ||
        item.shortZh ||
        item.short_zh ||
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
      weekend: {
        id: "weekend",
        label: "⚡ 微调、评测与选型（Track 2）",
        entry: "00a_quickstart.html",
        stops: [
          "00_overview.html",
          "00a_quickstart.html",
          "00c_audio-llm-interfaces-metrics.html",
          "01_problem-definition.html",
          "24_multimodal-sft-offline-preference.html",
          "27_audio-llm-safety-guardrails.html",
          "31_eval-principles-anti-shortcuts.html",
          "ecosystem.html",
        ],
      },
      agent: {
        id: "agent",
        label: "🛠️ 零基础与实时 Voice Agent（Track 1）",
        entry: "00a_quickstart.html",
        stops: [
          "00_overview.html",
          "00a_quickstart.html",
          "00b_sound-io-and-spectrograms.html",
          "00c_audio-llm-interfaces-metrics.html",
          "01_problem-definition.html",
          "03_front-end-enhancement-aec-kws-vad.html",
          "06_streaming-asr-core-algorithms.html",
          "12_omni-backbone-tmrope-deltanet.html",
          "17_pluggable-speech-output-codecs.html",
          "18_full-duplex-16step-webrtc-svad.html",
          "21_voice-agents-frameworks-edge-cases.html",
          "22_streaming-serving-quant-rollback.html",
          "31_eval-principles-anti-shortcuts.html",
          "research/07_capstone_voice_agent_and_omni_sft.html",
        ],
      },
      research: {
        id: "research",
        label: `🔬 全栈算法研究（${researchCount} 篇）`,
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
    const ssotCount = resolveSsotCount("documents.chapters_zh");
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
    const countNode = document.querySelector('[data-ssot-count="documents.chapters_zh"]');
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
    sprint: "weekend",
    tech_lead: "weekend",
    builder: "agent",
    llm_builder: "agent",
    zero_ramp: "agent",
    full_research: "research",
    weekend: "tech_lead",
    agent: "llm_builder",
    research: "full_research",
  };

  function findTrack(trackId) {
    if (!trackId) return null;
    if (TRACKS[trackId]) return TRACKS[trackId];
    const alt = TRACK_ALIASES[trackId];
    if (alt && TRACKS[alt]) return TRACKS[alt];
    return null;
  }

  hydrateSsotCounts();

  /* Redirect legacy overview anchors that moved from index.html -> 00_overview.html */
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

  /* Preserve shared anchor when toggling language on standalone portable page */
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

  /* Standalone portable page theme toggle */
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
      themeBtn.textContent = dark ? "浅色" : "暗黑";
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

  /* Hero Right 2-Tab Audible Hook */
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

  /* Hero Tab 2: Duplex / Cascade / Barge-In mode toggle */
  const duplexBtns = [...document.querySelectorAll("[data-duplex-mode]")];
  const duplexBars = document.querySelector("[data-duplex-bars]");
  const duplexNote = document.getElementById("course-duplex-note");
  const duplexNotes = {
    duplex:
      "原生全双工以 12.5 Hz 双流边听边说，320 ms 即可开口，逼近人类约 200 ms 的面对面接话节拍。",
    cascade:
      "传统三级级联需串行等待 VAD (300) + ASR (200) + LLM (350) + TTS (220) + 网络 (80) = 1,150 ms，冷场感明显。",
    bargein:
      "五态状态机在用户轻声“嗯嗯”时维持 DUAL 不断流；真实插话在 150–170 ms 内停嘴并按已播毫秒回滚 KV Cache。",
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

  /* LocalStorage omni_progress_v1 reader & Guided Track writer */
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

  function writeProgress(patch) {
    const prev = readProgress() || {};
    const next = Object.assign({}, prev, patch, { updatedAt: new Date().toISOString() });
    try {
      localStorage.setItem(PROGRESS_KEY, JSON.stringify(next));
      if (next.track) localStorage.setItem(TRACK_COMPAT_KEY, String(next.track));
    } catch (_e) {}
    return next;
  }

  function extractVisitedList(prog) {
    if (!prog || typeof prog !== "object") return [];
    const cand = prog.completed || prog.visited || prog.pages || prog.chapters;
    if (Array.isArray(cand)) return cand.map(String);
    if (cand && typeof cand === "object") {
      return Object.keys(cand).filter((k) => Boolean(cand[k]));
    }
    return [];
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
    const track = findTrack(prog.track);
    const trackId = track ? track.id : "";
    const lastPage = typeof prog.lastPage === "string" && prog.lastPage ? prog.lastPage : "";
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
      const firstTrack = TRACKS.weekend || TRACKS.zero_ramp || TRACKS[Object.keys(TRACKS)[0]];
      nextHref = firstTrack ? firstTrack.entry : "00a_quickstart.html";
    }

    const pillEl = document.getElementById("course-resume-track");
    const titleEl = document.getElementById("course-resume-title");
    const metaEl = document.getElementById("course-resume-meta");
    const fillEl = document.getElementById("course-resume-fill");
    const linkEl = document.getElementById("course-resume-link");

    if (pillEl) pillEl.textContent = track ? track.label : "继续学习";
    if (titleEl) {
      titleEl.textContent = prog.lastTitle
        ? `上次停在：${prog.lastTitle}`
        : track
          ? `已为你锁定「${track.label}」`
          : "欢迎回来，继续上次阅读";
    }
    if (metaEl) {
      metaEl.textContent = track
        ? `当前轨道已完成 ${done} / ${total} 站（${pct}%）`
        : `累计已读 ${done} / ${total} 篇（${pct}%）`;
    }
    if (fillEl) fillEl.style.width = `${pct}%`;
    if (linkEl) linkEl.setAttribute("href", nextHref);

    bar.hidden = false;

    document.querySelectorAll("[data-track-card]").forEach((card) => {
      const cid = card.dataset.trackCard;
      const active = cid === trackId || (cid && TRACK_ALIASES[cid] === trackId);
      card.classList.toggle("is-active-track", Boolean(active));
    });
  }

  renderResumeBar();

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
        writeProgress({
          track: track.id,
          trackStops: track.stops,
          lastPage: entry,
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
      metaParts.push(`${entry.pages} 页`);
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
    dlLink.textContent = target.external ? "Releases 下载 ↗" : "下载本册 PDF →";
    actions.appendChild(dlLink);

    const cmdBtn = document.createElement("button");
    cmdBtn.type = "button";
    cmdBtn.className = "course-resume-switch";
    cmdBtn.style.padding = "2px 9px";
    cmdBtn.style.fontSize = ".76rem";
    cmdBtn.textContent = "复制验签命令";
    cmdBtn.addEventListener("click", () => {
      const cmd = `python3 scripts/download_pdfs.py --vol ${volKey} --lang ${lang}`;
      copyTextToClipboard(cmd).then((ok) => {
        flashButtonLabel(cmdBtn, ok ? "已复制 ✓" : "请手动复制", "请手动复制");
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
    checkbox.setAttribute("aria-label", `将 ${volKey} 加入批量下载命令`);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) selectedVols.add(volKey);
      else selectedVols.delete(volKey);
      onSelectionChange();
    });
    pickLabel.appendChild(checkbox);
    pickLabel.appendChild(document.createTextNode("加入批量命令"));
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

    let activeLang = (tiersRoot && tiersRoot.dataset.lang) || "zh";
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
        summary.textContent = `展开更多分册与工具书别册（${tier3.length} 册）`;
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
          flashButtonLabel(btn, ok ? "已复制 ✓" : "请手动复制", "请手动复制");
        });
      });
    }

    if (allCmdBtn) {
      allCmdBtn.addEventListener("click", () => {
        const cmd = `python3 scripts/download_pdfs.py --all --lang ${activeLang}`;
        if (cliCode) cliCode.textContent = cmd;
        copyTextToClipboard(cmd).then((ok) => {
          flashButtonLabel(allCmdBtn, ok ? "已复制全套命令 ✓" : "请手动复制", "请手动复制");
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

  /* Mutual exclusion across all audio players on the landing page */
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
