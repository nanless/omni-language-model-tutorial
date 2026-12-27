(() => {
  "use strict";

  const PROGRESS_KEY = "omni_progress_v1";
  const TRACK_COMPAT_KEY = "omni_guided_track";

  const TRACKS = {
    weekend: {
      id: "weekend",
      label: "⚡ 周末速览（6 站）",
      entry: "00a_quickstart.html",
      stops: [
        "00a_quickstart.html",
        "01_problem-definition.html",
        "06_multistream-omni-architectures.html",
        "09_full-duplex-dialogue.html",
        "15_evaluation-benchmarks-selection.html",
        "ecosystem.html",
      ],
    },
    agent: {
      id: "agent",
      label: "🛠️ Voice Agent 实战（12 站）",
      entry: "00a_quickstart.html",
      stops: [
        "00a_quickstart.html",
        "01_problem-definition.html",
        "02_acoustic-frontends-ssl.html",
        "03_neural-codecs-tokenizers.html",
        "04_asr-translation-speaker.html",
        "05_tts-speech-generation.html",
        "06_multistream-omni-architectures.html",
        "09_full-duplex-dialogue.html",
        "10_voice-agent-engineering.html",
        "14_streaming-serving-edge.html",
        "15_evaluation-benchmarks-selection.html",
        "research/07_capstone_voice_agent_and_omni_sft.html",
      ],
    },
    research: {
      id: "research",
      label: "🔬 算法深研（26 篇）",
      entry: "00_math-foundations.html",
      stops: [
        "00_math-foundations.html",
        "01_problem-definition.html",
        "02_acoustic-frontends-ssl.html",
        "03_neural-codecs-tokenizers.html",
        "04_asr-translation-speaker.html",
        "05_tts-speech-generation.html",
        "06_multistream-omni-architectures.html",
        "07_audio-understanding-reasoning.html",
        "08_music-sfx-av-generation.html",
        "09_full-duplex-dialogue.html",
        "10_voice-agent-engineering.html",
        "11_data-engineering-and-multimodal-pretraining.html",
        "12_multimodal-sft-and-preference.html",
        "13_audio-reinforcement-learning.html",
        "14_streaming-serving-edge.html",
        "15_evaluation-benchmarks-selection.html",
        "16_safety-watermarking-privacy.html",
        "17_continuous-and-diffusion-audio-lm.html",
        "18_spatial-array-enhancement-bridge.html",
        "19_embodied-av-avatars-gui-agents.html",
        "20_clinical-neuro-and-scientific-acoustics.html",
      ],
    },
  };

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
          "course-roadmap",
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
    const trackId = prog.track && TRACKS[prog.track] ? prog.track : "";
    const lastPage = typeof prog.lastPage === "string" && prog.lastPage ? prog.lastPage : "";
    if (!trackId && !lastPage && visited.length === 0) {
      bar.hidden = true;
      return;
    }

    const track = trackId ? TRACKS[trackId] : null;
    const total = track ? track.stops.length : 26;
    const done = track
      ? track.stops.filter((s) => visited.includes(s)).length
      : Math.min(26, visited.length);
    const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;

    let nextHref = lastPage;
    if (!nextHref && track) {
      nextHref = track.stops.find((s) => !visited.includes(s)) || track.entry;
    }
    if (!nextHref) nextHref = "00a_quickstart.html";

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
      card.classList.toggle("is-active-track", card.dataset.trackCard === trackId);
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
      const track = tid && TRACKS[tid] ? TRACKS[tid] : null;
      const entry = btn.dataset.trackEntry || (track ? track.entry : "00a_quickstart.html");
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
