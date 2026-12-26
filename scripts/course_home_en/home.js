(() => {
  if (!window.OmniSite) {
    const peer = document.querySelector(".course-lang, .topnav-lang");
    if (peer) {
      const rawHref = peer.getAttribute("href");
      if (rawHref && !rawHref.startsWith("#")) {
        const sharedAnchors = new Set([
          "course-home",
          "course-three-tracks",
          "course-cases",
          "course-tasks",
          "course-labs",
          "course-path",
          "course-engineering",
          "main-content",
        ]);
        function keepCoursePosition() {
          let anchor = location.hash.slice(1);
          try {
            anchor = decodeURIComponent(anchor);
          } catch {
            // Literal percent signs remain valid in fragment identifiers.
          }
          const base = rawHref.split("#", 1)[0];
          const canonicalRe = /^(?:sec-|e\d{2}[a-z]?-\d{2}$|eq-|fig-|course-|main-content$)/i;
          const section = anchor ? document.getElementById(anchor) : null;
          const keep =
            (anchor && canonicalRe.test(anchor)) ||
            (section && (section.closest(".course") || sharedAnchors.has(anchor)));
          peer.setAttribute("href", keep ? `${base}#${encodeURIComponent(anchor)}` : base);
        }
        keepCoursePosition();
        window.addEventListener("hashchange", keepCoursePosition);
      }
    }
  }

  const themeBtn = document.querySelector("[data-course-theme-toggle]");
  if (themeBtn) {
    const THEME_KEY = "omni_tutorial_theme";
    function resolveTheme() {
      try {
        const saved = localStorage.getItem(THEME_KEY);
        if (saved === "dark" || saved === "light") return saved;
      } catch {
        // Storage may be unavailable in restricted contexts.
      }
      const cur = document.documentElement.dataset.theme;
      if (cur === "dark" || cur === "light") return cur;
      return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
        ? "dark"
        : "light";
    }
    function syncTheme(nextTheme) {
      const dark = nextTheme === "dark";
      document.documentElement.dataset.theme = dark ? "dark" : "light";
      themeBtn.setAttribute("aria-pressed", String(dark));
      themeBtn.textContent = dark ? "Light" : "Dark";
    }
    syncTheme(resolveTheme());
    themeBtn.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch {
        // Ignore storage write errors.
      }
      syncTheme(next);
    });
  }

  const scene = document.querySelector(".course-demo");
  if (scene) {
    const switches = scene.querySelector(".course-switch");
    const arrival = scene.querySelector(".course-arrival");
    const modeButtons = [...scene.querySelectorAll("[data-course-mode]")];
    const replay = scene.querySelector("[data-course-replay]");
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

    const modeNotes = {
      duplex:
        "Active mode: Native Thinker-Talker full-duplex (320 ms). Causal 12.5 Hz codec frames advance paired text and acoustic streams in parallel, cutting V2V latency 3.59x while preserving tone, laughter, and prosody.",
      cascade:
        "Active mode: Classic three-stage cascade (1150 ms). VAD endpointing (300 ms), ASR finalization (200 ms), LLM first token (350 ms), TTS first packet (220 ms), and network jitter (80 ms) stack serially while flattening paralinguistics at the text bottleneck.",
      bargein:
        "Active mode: Five-state barge-in with KV rollback. Front-end NLMS-AEC suppresses speaker echo by 32.38 dB; a gentle listener backchannel at 450 ms stays in DUAL mode without halting, whereas a decisive barge-in at 970 ms yields and rolls back KV state within 150 ms.",
    };

    if (switches) switches.hidden = false;

    function animate() {
      scene.classList.remove("course-playing");
      if (reduced.matches) return;
      void scene.offsetWidth;
      scene.classList.add("course-playing");
    }

    function motionPreferenceChanged() {
      if (replay) replay.hidden = reduced.matches;
      animate();
    }

    for (const button of modeButtons) {
      button.addEventListener("click", () => {
        const mode = button.dataset.courseMode;
        if (!mode || !modeNotes[mode]) return;
        scene.dataset.mode = mode;
        for (const option of modeButtons) {
          option.setAttribute("aria-pressed", String(option === button));
        }
        if (arrival) arrival.textContent = modeNotes[mode];
        animate();
      });
    }

    if (replay) replay.addEventListener("click", animate);
    if (typeof reduced.addEventListener === "function") {
      reduced.addEventListener("change", motionPreferenceChanged);
    }
    motionPreferenceChanged();
  }

  // Mutual exclusion across all A/B audition players for standalone portable pages
  // (skipped on the full site where site.js already manages global audio exclusivity).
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
