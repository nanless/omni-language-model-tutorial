/* ==========================================================================
   omni-language-model-tutorial — Core Course Site Runtime (v3.0)
   - Strict escHtml() / fmtRich() isolation (never swallows <BOS>/<0>/<1>)
   - Dark mode (omni_tutorial_theme) + 3-Tier Reading Depth (beginner/delta/full)
   - Offline Progress & Guided Tracks (localStorage.omni_progress_v1):
     dynamically hydrated from window.OMNI_SITE_TRACKS + URL ?track= + Track-Aware Pager
   - Collapsible 9-Volume Accordion Sidebar (Vol.0-Vol.8) + Completion Badges
   - 3px Reading Progress Bar + Section ScrollSpy + 80% Auto-Mastery
   - Zero-Dependency Fullscreen Zoomable Lightbox (Wheel + Pinch + Pan + Esc)
   - <OmniAcousticDeck> 2.0 Unified Acoustic Stethoscope:
     Liberated <td> Table Dock, Canvas Envelope + Red Playhead, ±0.5s, A-B Loop,
     0.75x/1x/1.25x, & 15ms Crossfade Same-Timestamp A/B Blind Hot-Switch
   - All-path ensureArchiveOpenForTarget(el) + serialized MathJax relayout +
     fitWideDisplayMath() + beforeprint/afterprint disclosure & math handling
   - Canonical cross-language #hash preservation, Glossary Tooltips, Micro-Sims
   ========================================================================== */
(function (root) {
  "use strict";

  var IS_EN = /^en/i.test(document.documentElement.lang || "");
  var THEME_KEY = "omni_tutorial_theme";
  var ZOOM_KEY = "omni_content_zoom";
  var ZOOM_LEVELS = [70, 80, 90, 100, 110, 120, 130, 140, 150];
  var ZOOM_MIN = ZOOM_LEVELS[0];
  var ZOOM_MAX = ZOOM_LEVELS[ZOOM_LEVELS.length - 1];
  var BEGINNER_KEY = "omni_tutorial_beginner";
  var READING_MODE_KEY = "omni_reading_mode";
  var PROGRESS_KEY = "omni_progress_v1";
  var TRACK_COMPAT_KEY = "omni_guided_track";
  var CANONICAL_CROSS_LANG_HASH_RE =
    /^#(?:sec-[A-Za-z0-9_-]+|eq-[A-Za-z0-9_-]+|fig-[A-Za-z0-9_-]+|e\d{2}[a-z]?-\d{2}|tab-[A-Za-z0-9_-]+|gl-[A-Za-z0-9_-]+|sym-[A-Za-z0-9_-]+|col-[A-Za-z0-9_-]+|course-[A-Za-z0-9_-]+|audio-assets|main-content)$/i;
  root.__omniAudioExclusiveBound = true;

  /* ---------------- 0. Guided Tracks & Chapter Catalog ---------------- */

  var STANDALONE_PAGE_TITLES = {
    "ecosystem.html": { zh: "生态选型与榜单", en: "Ecosystem & Model Selection" },
    "labs.html": { zh: "交互实验室与微玩具", en: "Interactive Labs & Micro-Toys" },
    "glossary.html": { zh: "术语表与符号防撞", en: "Glossary & Symbol Reference" },
    "architectures.html": { zh: "全景架构图鉴", en: "Architecture Atlas" }
  };

  var DEFAULT_CHAPTER_TITLES = {
    "00_overview.html": { zh: "导读：适用人群、前置知识说明与全书阅读路线", en: "Overview: Audience, Prerequisites, and Reading Paths" },
    "00a_quickstart.html": { zh: "快速上手：零 GPU 环境、首个音频原型与五档硬件显存账", en: "Quickstart: Zero-GPU Setup, First Prototype, and Five Hardware VRAM Tiers" },
    "00b_sound-io-and-spectrograms.html": { zh: "声音物理、音频读写规范、语谱图判读与六类常见故障排查", en: "Sound Physics, Audio I/O Conventions, Spectrogram Reading, and Six Common Failure Checks" },
    "00c_audio-llm-interfaces-metrics.html": { zh: "音频进入大语言模型的接口机制、三类架构路线、核心度量尺与 20 问索引", en: "Interfacing Audio with LLMs: Sequence Budgets, Three Paradigms, Core Metrics, and 20-Question Index" },
    "01_problem-definition.html": { zh: "第 1 章 · 问题定义、速率失配、级联信息瓶颈与六类全模态范式", en: "Chapter 1 · Problem Definition, Rate Mismatch, Cascade Bottlenecks, and Six Omni-Modal Paradigms" },
    "02_audio-io-physics-classical-features.html": { zh: "第 2 章 · 数字音频封装、硬件时钟漂移与经典声学特征", en: "Chapter 2 · Digital Audio Containers, Hardware Clock Drift, and Classical Acoustic Features" },
    "03_front-end-enhancement-aec-kws-vad.html": { zh: "第 3 章 · 语音系统前端门控：降噪、回声消除双路分叉、唤醒与多级端点检测", en: "Chapter 3 · Speech Front-End Gating: Denoising, Post-AEC Dual-Path Bifurcation, Wake-Word Detection, and Multi-Tier Endpointing" },
    "04_continuous-audio-encoders-alignment.html": { zh: "第 4 章 · 现代连续音频编码器主干与跨模态模长校准", en: "Chapter 4 · Modern Continuous Audio Encoder Backbones and Cross-Modal Norm Calibration" },
    "05_self-supervised-speech-audio-ssl.html": { zh: "第 5 章 · 八类自监督语音与通用音频表征学习", en: "Chapter 5 · Eight Families of Self-Supervised Speech and General Audio Representation Learning" },
    "06_streaming-asr-core-algorithms.html": { zh: "第 6 章 · 流式语音识别核心算法与解码引擎", en: "Chapter 6 · Streaming ASR Core Algorithms and Decoding Engines" },
    "07_flagship-asr-architectures.html": { zh: "第 7 章 · 主流语音识别架构剖析与前沿演进", en: "Chapter 7 · Flagship ASR Architectures and Frontier Evolution" },
    "08_asr-engineering-alignment-and-st.html": { zh: "第 8 章 · 语音识别工程实践、词级强制对齐、故障诊断与语音同声传译", en: "Chapter 8 · ASR Engineering, Word-Level Forced Alignment, Failure Diagnostics, and Simultaneous Speech Translation" },
    "09_speaker-diarization-tse-avsr.html": { zh: "第 9 章 · 说话人智能、鸡尾酒会语音分离与视听唇读抗噪", en: "Chapter 9 · Speaker Intelligence, Cocktail-Party Speech Separation, and Audio-Visual Lip-Reading" },
    "10_general-audio-sed-music-lalm.html": { zh: "第 10 章 · 通用声景、声音事件检测、音乐理解与音频语言模型演进", en: "Chapter 10 · General Soundscapes, Sound Event Detection, Music Understanding, and LALM Evolution" },
    "11_paralinguistics-emotion-asa.html": { zh: "第 11 章 · 副语言特征、情感与反讽识别、说话人去偏及听觉场景分析", en: "Chapter 11 · Paralinguistics, Emotion and Sarcasm Recognition, Speaker Debiasing, and Auditory Scene Analysis" },
    "12_omni-backbone-tmrope-deltanet.html": { zh: "第 12 章 · 全模态主干底层机制：多帧率前端、序列交错、三维位置编码与混合注意力", en: "Chapter 12 · Omni-Modal Backbone Internals: Multi-Rate Front-Ends, Sequence Interleaving, 3D Positional Encoding, and Hybrid Attention" },
    "13_omni-thinker-architectures-part1.html": { zh: "第 13 章 · 全模态理解主干剖析（上）：双脑稀疏专家与前沿旗舰", en: "Chapter 13 · Dissecting Omni-Modal Understanding Backbones (Part 1): Dual-Brain Sparse MoE and Frontier Flagships" },
    "14_omni-thinker-architectures-part2.html": { zh: "第 14 章 · 全模态理解主干剖析（下）：端侧轻量、防遗忘隔离与单流演进", en: "Chapter 14 · Dissecting Omni-Modal Understanding Backbones (Part 2): Edge-Lightweight, Anti-Forgetting Isolation, and Single-Stream Evolution" },
    "15_acoustic-reasoning-long-memory.html": { zh: "第 15 章 · 声学多跳推理、长上下文记忆与听觉工具调用", en: "Chapter 15 · Acoustic Multi-Hop Reasoning, Long-Context Memory, and Audio Tool-Calling" },
    "16_mechanistic-interp-audiosae-steer.html": { zh: "第 16 章 · 音频大模型机械可解释性：AudioSAE 与 SARSteer 正交安全转向", en: "Chapter 16 · Mechanistic Interpretability for Audio LLMs: AudioSAE and SARSteer Orthogonal Safety Steering" },
    "17_pluggable-speech-output-codecs.html": { zh: "第 17 章 · 可插拔流式语音输出接口与神经音频编解码基础", en: "Chapter 17 · Pluggable Streaming Speech Output Interfaces and Neural Audio Codec Foundations" },
    "18_full-duplex-16step-webrtc-svad.html": { zh: "第 18 章 · 全双工实时交互基础：进麦到回耳 16 步主链、WebRTC/AEC3 与轮次预测", en: "Chapter 18 · Full-Duplex Real-Time Interaction Foundations: The 16-Step Mic-to-Ear Chain, WebRTC/AEC3, and Turn Projection" },
    "19_full-duplex-parallel-tdm-continuous.html": { zh: "第 19 章 · 全双工对话架构（上）：并行双流、时分复用与无编解码连续双流", en: "Chapter 19 · Full-Duplex Dialogue Architectures (Part I): Parallel Dual-Stream, Time-Division Multiplexing, and Codec-Free Continuous Streams" },
    "20_full-duplex-bypass-ssm-frontiers.html": { zh: "第 20 章 · 全双工对话架构（下）：冻结旁路、状态空间与原生前沿突破", en: "Chapter 20 · Full-Duplex Dialogue Architectures (Part II): Frozen Bypasses, State-Space Models, and Native Frontiers" },
    "21_voice-agents-frameworks-edge-cases.html": { zh: "第 21 章 · 实时语音智能体架构、生产边界与系统选型", en: "Chapter 21 · Real-Time Voice Agent Architecture, Production Edge Cases, and System Selection" },
    "22_streaming-serving-quant-rollback.html": { zh: "第 22 章 · 全模态流式推理服务、异构量化门禁与毫秒级回滚", en: "Chapter 22 · Omni-Modal Streaming Serving, Heterogeneous Quantization Gates, and Millisecond Rollback" },
    "23_data-pipelines-omni-pretraining.html": { zh: "第 23 章 · 双轨音频数据清洗流水线与全模态预训练", en: "Chapter 23 · Dual-Track Audio Data Curation and Omni-Modal Pretraining" },
    "24_multimodal-sft-offline-preference.html": { zh: "第 24 章 · 多模态监督微调（SFT）、防遗忘与离线偏好优化", en: "Chapter 24 · Multimodal Supervised Fine-Tuning (SFT), Anti-Forgetting, and Offline Preference Optimization" },
    "25_audio-online-rl-optimizers.html": { zh: "第 25 章 · 音频在线强化学习（上）：策略梯度直觉、KL 估计器与六大 RLVR 优化器", en: "Chapter 25 · Audio Online Reinforcement Learning (Part I): Policy Gradient Intuition, KL Estimators, and Six RLVR Optimizers" },
    "26_audio-online-rl-domains.html": { zh: "第 26 章 · 音频在线强化学习（下）：Thinker 四大战场、反事实防作弊与可微奖励边界", en: "Chapter 26 · Audio Online Reinforcement Learning (Part II): Four Thinker Battlefields, Counterfactual Anti-Cheating, and Differentiable Reward Boundaries" },
    "27_audio-llm-safety-guardrails.html": { zh: "第 27 章 · 全模态音频安全攻击面、纵深护栏与安全评测", en: "Chapter 27 · Omni-Modal Audio Safety Attack Surfaces, Defense-in-Depth Guardrails, and Safety Evaluation" },
    "28_forgery-localization-watermarks.html": { zh: "第 28 章 · 局部深度伪造定位、主动音频水印、声纹匿名化与全球法规合规", en: "Chapter 28 · Partial Deepfake Localization, Active Audio Watermarks, Voiceprint Anonymization, and Global Compliance" },
    "29_corpora-asr-dialects-speaker.html": { zh: "第 29 章 · 语音识别、中文方言、多说话人与视听语料及 9 类工业标注", en: "Chapter 29 · Speech Recognition, Chinese Dialects, Multi-Speaker, and Audiovisual Corpora with 9 Industrial Annotation Formats" },
    "30_corpora-understanding-annotations.html": { zh: "第 30 章 · 通用声景、音乐、副语言、全双工、安全语料及 12 类工业标注", en: "Chapter 30 · General Soundscapes, Music, Paralinguistics, Full-Duplex, and Safety Corpora with 12 Industrial Annotation Formats" },
    "31_eval-principles-anti-shortcuts.html": { zh: "第 31 章 · 音频评测原则、四大红线八要素与反刷分工程方法", en: "Chapter 31 · Audio Evaluation Principles, Four Red Lines, Eight Elements, and Anti-Shortcut Engineering" },
    "32_benchmarks-tracks-1-2-cases.html": { zh: "第 32 章 · 音频评测基准全景（上）：赛道 1–2 的 21 大基准与 20 道真题剖析", en: "Chapter 32 · Audio Evaluation Benchmarks (Part I): 21 Core Benchmarks and 20 Real Cases across Tracks 1–2" },
    "33_benchmarks-tracks-3-5-cases.html": { zh: "第 33 章 · 音频评测基准全景（中）：赛道 3–5 24 大基准与 24 道真题剖析", en: "Chapter 33 · Audio Evaluation Benchmarks (Part II): 24 Core Benchmarks and 24 Diagnostic Cases Across Tracks 3–5" },
    "34_benchmarks-tracks-6-7-hardcases.html": { zh: "第 34 章 · 音频评测基准全景（下）：赛道 6–7 20 大基准、16 道真题与 5 条极端难例剖析", en: "Chapter 34 · Audio Evaluation Benchmarks (Part III): 20 Core Benchmarks Across Tracks 6–7, 16 Diagnostic Cases, and 5 Hard-Case Dissections" },
    "35_elective-modern-acoustic-generation.html": { zh: "第 35 章 · 选修专论：现代声学生成、流匹配、连续潜空间与离散扩散音频语言模型", en: "Chapter 35 · Elective Monograph: Modern Acoustic Generation, Flow Matching, Continuous Latent Space, and Discrete Diffusion Audio Language Models" },
    "36_elective-music-sfx-av-separation.html": { zh: "第 36 章 · 选修扩展 Ⅱ：宽带音效、长曲音乐、音画同步与开放指令分离", en: "Chapter 36 · Elective Extension II: Broadband SFX, Long-Form Music, Audiovisual Sync, and Open-Prompt Separation" },
    "37_elective-spatial-arrays-avatars-embodied.html": { zh: "第 37 章 · 选修专题：空间阵列前端接口、实时数字人与具身安全急停", en: "Chapter 37 · Elective Topic: Spatial Array Front-End Interfaces, Real-Time Avatars, and Embodied Safety E-Stop" },
    "38_appendix-symbols-math.html": { zh: "附录 A · 全局符号基准、红队防撞规则与 11 旗舰张量轴序总纲", en: "Appendix A · Global Notation Standard, Red-Team Anti-Collision Rules, and Tensor Axis Reference for 11 Flagship Models" },
    "39_appendix-triage-and-review.html": { zh: "附录 B · 全栈排障总览、8 类生产崩溃速查与 30 问音频大模型评审清单", en: "Appendix B · Full-Stack Fault Triage Overview, 8 Production Failure Cheat Sheets, and 30-Question Audio LLM Review Checklist" },
    "40_appendix-advanced-math.html": { zh: "附录 C · 全书高阶数学推导与六大新定理证明（T3 进阶卷）", en: "Appendix C: Advanced Mathematical Derivations and Six New Theorem Proofs (T3 Track)" }
  };

  var DEFAULT_TRACKS = {
    zero_ramp: {
      id: "zero_ramp",
      labelZh: "零基础入门 · 3.5 小时通关",
      shortZh: "零基础",
      labelEn: "Zero-Prerequisite Ramp · 3.5 h",
      shortEn: "Zero-Ramp",
      isFull: false,
      chapters: [
        "00_overview.html",
        "00a_quickstart.html",
        "00b_sound-io-and-spectrograms.html",
        "00c_audio-llm-interfaces-metrics.html"
      ]
    },
    llm_builder: {
      id: "llm_builder",
      labelZh: "LLM / 后端老兵 · 3 天搭语音助手",
      shortZh: "Agent",
      labelEn: "LLM / Backend Builder · 3 Days",
      shortEn: "Builder",
      isFull: false,
      chapters: [
        "00c_audio-llm-interfaces-metrics.html",
        "06_streaming-asr-core-algorithms.html",
        "07_flagship-asr-architectures.html",
        "17_pluggable-speech-output-codecs.html",
        "18_full-duplex-16step-webrtc-svad.html",
        "19_full-duplex-parallel-tdm-continuous.html",
        "20_full-duplex-bypass-ssm-frontiers.html",
        "21_voice-agents-frameworks-edge-cases.html",
        "22_streaming-serving-quant-rollback.html"
      ]
    },
    tech_lead: {
      id: "tech_lead",
      labelZh: "技术负责人 / 业务落地 · 2 天见效",
      shortZh: "选型落地",
      labelEn: "Tech Lead & Production · 2 Days",
      shortEn: "Tech Lead",
      isFull: false,
      chapters: [
        "00a_quickstart.html",
        "24_multimodal-sft-offline-preference.html",
        "27_audio-llm-safety-guardrails.html",
        "28_forgery-localization-watermarks.html",
        "31_eval-principles-anti-shortcuts.html",
        "ecosystem.html"
      ]
    },
    full_research: {
      id: "full_research",
      labelZh: "全量研究路线（全书 9 卷）",
      shortZh: "全量",
      labelEn: "Full Research Edition (All 9 Vols)",
      shortEn: "Full",
      isFull: true,
      chapters: Object.keys(DEFAULT_CHAPTER_TITLES)
    }
  };

  var TRACK_ID_ALIASES = {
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

  var TRACK_ID_V2_FALLBACK = {
    tech_lead: "weekend",
    sprint: "weekend",
    llm_builder: "agent",
    builder: "agent",
    zero_ramp: "agent",
    full_research: "research",
    all: "research"
  };

  function normalizeTrackId(rawId, tracksMap) {
    var map = tracksMap || getTracksMap();
    var clean = String(rawId || "").toLowerCase().trim();
    if (!clean) return "";
    if (map[clean]) return clean;
    var v3Mapped = TRACK_ID_ALIASES[clean];
    if (v3Mapped && map[v3Mapped]) return v3Mapped;
    var v2Mapped = TRACK_ID_V2_FALLBACK[clean];
    if (v2Mapped && map[v2Mapped]) return v2Mapped;
    return "";
  }

  function getChapterTitlesMap() {
    var dynamic = root.OMNI_CHAPTER_TITLES;
    if (dynamic && typeof dynamic === "object" && Object.keys(dynamic).length > 0) {
      return dynamic;
    }
    return DEFAULT_CHAPTER_TITLES;
  }

  function normalizeDynamicTracks(raw) {
    if (!raw || typeof raw !== "object") return null;
    var out = {};
    var count = 0;
    if (Array.isArray(raw)) {
      for (var i = 0; i < raw.length; i++) {
        var item = raw[i];
        if (!item || !item.id || !Array.isArray(item.chapters)) continue;
        var tid = String(item.id).toLowerCase().trim();
        out[tid] = {
          id: tid,
          labelZh: item.labelZh || item.label_zh || tid,
          shortZh: item.shortZh || item.short_zh || item.labelZh || item.label_zh || tid,
          labelEn: item.labelEn || item.label_en || tid,
          shortEn: item.shortEn || item.short_en || item.labelEn || item.label_en || tid,
          chapters: item.chapters.slice(),
          isFull: Boolean(item.isFull || item.is_full || tid === "research" || tid === "full_research")
        };
        count++;
      }
      return count > 0 ? out : null;
    }
    var keys = Object.keys(raw);
    for (var k = 0; k < keys.length; k++) {
      var rk = keys[k];
      var tr = raw[rk];
      if (!tr || typeof tr !== "object" || !Array.isArray(tr.chapters)) continue;
      var normId = String(tr.id || rk).toLowerCase().trim();
      out[normId] = {
        id: normId,
        labelZh: tr.labelZh || tr.label_zh || normId,
        shortZh: tr.shortZh || tr.short_zh || tr.labelZh || tr.label_zh || normId,
        labelEn: tr.labelEn || tr.label_en || normId,
        shortEn: tr.shortEn || tr.short_en || tr.labelEn || tr.label_en || normId,
        chapters: tr.chapters.slice(),
        isFull: Boolean(tr.isFull || tr.is_full || normId === "research" || normId === "full_research")
      };
      count++;
    }
    return count > 0 ? out : null;
  }

  function getTracksMap() {
    var dynamic = normalizeDynamicTracks(root.OMNI_SITE_TRACKS);
    return dynamic || DEFAULT_TRACKS;
  }

  function getDefaultTrackId(tracksMap) {
    var map = tracksMap || getTracksMap();
    if (map.full_research) return "full_research";
    if (map.research) return "research";
    var keys = Object.keys(map);
    return keys.length ? keys[0] : "research";
  }

  function isTrackFull(trackObj) {
    if (!trackObj) return true;
    return Boolean(trackObj.isFull || trackObj.id === "research" || trackObj.id === "full_research");
  }

  function isTrackableChapterKey(pageKey) {
    if (!pageKey) return false;
    var titles = getChapterTitlesMap();
    if (titles[pageKey]) return true;
    if (/^(?:research|ecosystem|extensions|docs\/extensions|exercises)\//i.test(pageKey)) return true;
    if (/^(?:\d{2}[a-z]?_|elective_)/i.test(pageKey)) return true;
    return false;
  }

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
    if (/^(?:https?:\/\/|#|\/|\.\.?\/|[A-Za-z0-9._-]+\/|[A-Za-z0-9._-]+\.(?:html|md|pdf|wav|ogg|png|svg|jpg|jpeg|webp))/i.test(u)) {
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

  /* ---------------- Toast & Path Helpers ---------------- */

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
    }, 2400);
  }

  function getMeta(name, fallback) {
    var m = document.querySelector('meta[name="' + name + '"]');
    return m ? (m.getAttribute("content") || fallback) : fallback;
  }

  function getSiteRootPrefix() {
    var docEl = document.documentElement;
    if (docEl && docEl.hasAttribute("data-asset-prefix")) {
      return docEl.dataset.assetPrefix || "";
    }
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

  var SUBDIR_PAGE_KEY_RE = /(?:^|\/)((?:docs\/extensions|extensions|ecosystem|research|exercises)\/[^/]+\.html)$/i;

  function getCurrentPageKey() {
    var path = (window.location && window.location.pathname) ? window.location.pathname : "";
    path = path.replace(/\\/g, "/");
    var m = path.match(SUBDIR_PAGE_KEY_RE);
    if (m) return m[1];
    var parts = path.split("/");
    var last = parts[parts.length - 1] || "index.html";
    return last.indexOf(".html") !== -1 ? last : "index.html";
  }

  function normalizeChapterHrefKey(rawHref) {
    if (!rawHref) return "";
    var clean = String(rawHref).split(/[?#]/)[0].replace(/\\/g, "/");
    var rm = clean.match(SUBDIR_PAGE_KEY_RE);
    if (rm) return rm[1];
    var parts = clean.split("/");
    return parts[parts.length - 1] || "";
  }

  function getChapterTitle(pageKey) {
    var titles = getChapterTitlesMap();
    var rec = titles[pageKey] || STANDALONE_PAGE_TITLES[pageKey];
    if (rec) {
      if (typeof rec === "string") return rec;
      return IS_EN ? (rec.en || rec.zh || pageKey) : (rec.zh || rec.en || pageKey);
    }
    var link = document.querySelector('.sidebar .nav-list a[href$="' + pageKey + '"]');
    if (link) {
      var txtNode = link.querySelector(".nav-link-text") || link;
      return (txtNode.textContent || pageKey).trim();
    }
    return pageKey.replace(/\.html$/i, "");
  }

  /* ---------------- 2. Offline Progress & Guided Tracks (omni_progress_v1) ---------------- */

  var progressState = null;

  function mergeUniquePages(lists, excludePage) {
    var out = [];
    var seen = Object.create(null);
    for (var i = 0; i < lists.length; i++) {
      var arr = lists[i];
      if (!Array.isArray(arr)) continue;
      for (var j = 0; j < arr.length; j++) {
        var k = String(arr[j] || "").trim();
        if (!k || (excludePage && k === excludePage) || seen[k]) continue;
        seen[k] = true;
        out.push(k);
      }
    }
    return out;
  }

  function readRawProgressStorage() {
    try {
      var raw = localStorage.getItem(PROGRESS_KEY);
      if (!raw) return null;
      var parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : null;
    } catch (_e) {
      return null;
    }
  }

  function defaultProgressState() {
    var tracks = getTracksMap();
    var defId = getDefaultTrackId(tracks);
    return {
      version: 1,
      track: defId,
      activeTrack: defId,
      readingDepth: "full",
      completedChapters: [],
      visited: [],
      lastPage: "",
      lastTitle: "",
      lastVisited: null,
      updatedAt: Date.now()
    };
  }

  function loadProgressState(forceReload) {
    if (progressState && !forceReload) return progressState;
    var tracks = getTracksMap();
    var base = defaultProgressState();
    try {
      var parsed = readRawProgressStorage();
      if (parsed) {
        var compatTrack = "";
        try { compatTrack = localStorage.getItem(TRACK_COMPAT_KEY) || ""; } catch (_e2) {}
        var resolvedTrack =
          normalizeTrackId(parsed.track, tracks) ||
          normalizeTrackId(parsed.activeTrack, tracks) ||
          normalizeTrackId(compatTrack, tracks);
        if (resolvedTrack) {
          base.activeTrack = resolvedTrack;
          base.track = resolvedTrack;
        }
        if (parsed.readingDepth === "beginner" || parsed.readingDepth === "delta" || parsed.readingDepth === "full") {
          base.readingDepth = parsed.readingDepth;
        }
        base.completedChapters = mergeUniquePages([parsed.completedChapters, parsed.completed]);
        base.visited = mergeUniquePages([parsed.visited, base.completedChapters]);
        if (parsed.lastVisited && typeof parsed.lastVisited === "object" && parsed.lastVisited.page) {
          base.lastVisited = {
            page: String(parsed.lastVisited.page),
            title: String(parsed.lastVisited.title || parsed.lastTitle || getChapterTitle(String(parsed.lastVisited.page))),
            scrollPct: Math.max(0, Math.min(100, Math.round(Number(parsed.lastVisited.scrollPct) || 0))),
            timestamp: Number(parsed.lastVisited.timestamp) || Date.now()
          };
          base.lastPage = base.lastVisited.page;
          base.lastTitle = base.lastVisited.title;
        } else if (typeof parsed.lastPage === "string" && parsed.lastPage.trim()) {
          var lp = parsed.lastPage.trim();
          var lt = (typeof parsed.lastTitle === "string" && parsed.lastTitle.trim()) ? parsed.lastTitle.trim() : getChapterTitle(lp);
          base.lastPage = lp;
          base.lastTitle = lt;
          base.lastVisited = {
            page: lp,
            title: lt,
            scrollPct: 0,
            timestamp: Number(parsed.updatedAt) || Date.now()
          };
        }
        if (Number(parsed.updatedAt) > 0) base.updatedAt = Number(parsed.updatedAt);
      } else {
        var compatOnly = "";
        try { compatOnly = localStorage.getItem(TRACK_COMPAT_KEY) || ""; } catch (_e3) {}
        var normCompat = normalizeTrackId(compatOnly, tracks);
        if (normCompat) {
          base.activeTrack = normCompat;
          base.track = normCompat;
        }
        if (localStorage.getItem(BEGINNER_KEY) === "1") {
          base.readingDepth = "beginner";
        }
      }
    } catch (_e) {}
    progressState = base;
    return progressState;
  }

  function saveProgressState(opts) {
    if (!progressState) return;
    var tracks = getTracksMap();
    var normTrack = normalizeTrackId(progressState.activeTrack || progressState.track, tracks) || getDefaultTrackId(tracks);
    progressState.activeTrack = normTrack;
    progressState.track = normTrack;
    progressState.updatedAt = Date.now();

    var removedPage = (opts && typeof opts.removedPage === "string") ? opts.removedPage : "";
    var existing = readRawProgressStorage() || {};
    var mergedCompleted = mergeUniquePages([progressState.completedChapters], removedPage);
    var mergedVisited = mergeUniquePages([existing.visited, progressState.visited, mergedCompleted], removedPage);
    progressState.completedChapters = mergedCompleted;
    progressState.visited = mergedVisited;

    var lv = progressState.lastVisited && progressState.lastVisited.page
      ? progressState.lastVisited
      : (existing.lastVisited && existing.lastVisited.page ? existing.lastVisited : null);
    var lastPage = (lv && lv.page) || progressState.lastPage || existing.lastPage || "";
    var lastTitle = (lv && lv.title) || progressState.lastTitle || existing.lastTitle || (lastPage ? getChapterTitle(lastPage) : "");
    if (lastPage) {
      progressState.lastPage = lastPage;
      progressState.lastTitle = lastTitle;
      progressState.lastVisited = lv || {
        page: lastPage,
        title: lastTitle || lastPage,
        scrollPct: 0,
        timestamp: progressState.updatedAt
      };
    }

    var trackObj = tracks[normTrack];
    var payload = Object.assign({}, existing, {
      version: 1,
      track: normTrack,
      activeTrack: normTrack,
      trackStops: (trackObj && Array.isArray(trackObj.chapters)) ? trackObj.chapters.slice() : existing.trackStops,
      readingDepth: progressState.readingDepth,
      completed: mergedCompleted,
      completedChapters: mergedCompleted,
      visited: mergedVisited,
      lastPage: progressState.lastPage || "",
      lastTitle: progressState.lastTitle || "",
      lastVisited: progressState.lastVisited || null,
      updatedAt: progressState.updatedAt
    });

    try {
      localStorage.setItem(PROGRESS_KEY, JSON.stringify(payload));
      localStorage.setItem(TRACK_COMPAT_KEY, normTrack);
      localStorage.setItem(BEGINNER_KEY, progressState.readingDepth === "beginner" ? "1" : "0");
    } catch (_e) {}

    if (!(opts && opts.silentEvent)) {
      try {
        window.dispatchEvent(new CustomEvent("omni:progress-change", {
          detail: { source: "site-js", track: normTrack }
        }));
      } catch (_e) {}
    }
  }

  function getActiveTrackObj() {
    var tracks = getTracksMap();
    var st = loadProgressState();
    return tracks[st.activeTrack] || tracks[getDefaultTrackId(tracks)];
  }

  function isChapterCompleted(pageKey) {
    var st = loadProgressState();
    return st.completedChapters.indexOf(pageKey) !== -1;
  }

  function setChapterCompleted(pageKey, done, silent) {
    if (!pageKey || pageKey === "index.html" || pageKey === "labs.html" ||
        pageKey === "ecosystem.html" || pageKey === "glossary.html" ||
        pageKey === "architectures.html") {
      return false;
    }
    var st = loadProgressState();
    var idx = st.completedChapters.indexOf(pageKey);
    var changed = false;
    if (done && idx === -1) {
      st.completedChapters.push(pageKey);
      if (st.visited.indexOf(pageKey) === -1) st.visited.push(pageKey);
      changed = true;
    } else if (!done && idx !== -1) {
      st.completedChapters.splice(idx, 1);
      var vIdx = st.visited.indexOf(pageKey);
      if (vIdx !== -1) st.visited.splice(vIdx, 1);
      changed = true;
    }
    if (changed) {
      saveProgressState(done ? undefined : { removedPage: pageKey });
      refreshSidebarTrackUI();
      refreshCompletionBarUI();
      if (!silent) {
        showToast(IS_EN
          ? (done ? "Chapter marked as mastered ✓" : "Chapter completion cleared")
          : (done ? "已标记本章已掌握 ✓" : "已取消本章掌握标记"));
      }
    }
    return changed;
  }

  function setActiveTrack(trackId, silent) {
    var tracks = getTracksMap();
    var id = normalizeTrackId(trackId, tracks);
    if (!id || !tracks[id]) return false;
    var st = loadProgressState();
    st.activeTrack = id;
    st.track = id;
    saveProgressState();
    refreshSidebarTrackUI();
    refreshCompletionBarUI();
    updateTrackAwarePager();
    if (!silent) {
      var tr = tracks[id];
      showToast(IS_EN
        ? ("Active track: " + tr.labelEn)
        : ("已切换学习轨道：" + tr.labelZh));
    }
    return true;
  }

  function recordLastVisited(scrollPct) {
    var pageKey = getCurrentPageKey();
    if (!pageKey || pageKey === "index.html" || pageKey === "labs.html" ||
        pageKey === "ecosystem.html" || pageKey === "glossary.html" ||
        pageKey === "architectures.html") {
      return;
    }
    var st = loadProgressState();
    var h1 = document.querySelector(".main h1, .content h1");
    var title = h1 ? (h1.textContent || "").trim() : getChapterTitle(pageKey);
    var pctVal = Math.max(0, Math.min(100, Math.round(Number(scrollPct) || 0)));
    if (st.lastVisited && st.lastVisited.page === pageKey && pctVal === 0 && st.lastVisited.scrollPct > 0) {
      pctVal = st.lastVisited.scrollPct;
    }
    st.lastPage = pageKey;
    st.lastTitle = title || pageKey;
    st.lastVisited = {
      page: pageKey,
      title: title || pageKey,
      scrollPct: pctVal,
      timestamp: Date.now()
    };
    if (isTrackableChapterKey(pageKey) && st.visited.indexOf(pageKey) === -1) {
      st.visited.push(pageKey);
    }
    saveProgressState();
  }

  function applyTrackFromUrl() {
    try {
      var search = window.location && window.location.search ? window.location.search : "";
      if (!search || search.indexOf("track=") === -1) return;
      var params = new URLSearchParams(search);
      var t = (params.get("track") || "").toLowerCase().trim();
      var tracks = getTracksMap();
      var normId = normalizeTrackId(t, tracks);
      if (normId && tracks[normId]) {
        var st = loadProgressState();
        var changed = st.activeTrack !== normId;
        st.activeTrack = normId;
        st.track = normId;
        saveProgressState();
        if (changed) {
          var tr = tracks[normId];
          setTimeout(function () {
            showToast(IS_EN
              ? ("Activated " + tr.labelEn)
              : ("已按链接激活：" + tr.labelZh));
          }, 120);
        }
      }
    } catch (_e) {}
  }

  function renderHomeResumeBanner() {
    var pageKey = getCurrentPageKey();
    if (pageKey !== "index.html") return;
    // Course home already ships #course-resume-bar managed by home.js; avoid duplicate banner
    if (document.getElementById("course-resume-bar")) return;
    var st = loadProgressState();
    if (!st.lastVisited || !st.lastVisited.page || st.lastVisited.page === "index.html") return;
    var targetHref = getSiteRootPrefix() + st.lastVisited.page;
    if (!isSafeHref(targetHref)) return;

    var slot = document.getElementById("omni-resume-bar");
    var track = getActiveTrackObj();
    var doneCount = 0;
    for (var i = 0; i < track.chapters.length; i++) {
      if (isChapterCompleted(track.chapters[i])) doneCount++;
    }
    var pct = st.lastVisited.scrollPct || 0;
    var html =
      '<div class="omni-resume-banner" role="region" aria-label="' + escHtml(IS_EN ? "Continue reading" : "上次阅读进度") + '">' +
        '<div>' +
          '<strong>' + escHtml(IS_EN ? "Continue Reading: " : "上次读到：") + '</strong>' +
          '<span>' + escHtml(st.lastVisited.title || getChapterTitle(st.lastVisited.page)) + '</span>' +
          ' <span style="opacity:0.8">(' + escHtml(pct + "%") + ' · ' +
            escHtml(IS_EN ? (track.shortEn + " " + doneCount + "/" + track.chapters.length) : (track.shortZh + " " + doneCount + "/" + track.chapters.length)) +
          ')</span>' +
        '</div>' +
        '<div class="omni-resume-banner-actions">' +
          '<a class="omni-resume-cta" href="' + escHtml(targetHref) + '">' +
            escHtml(IS_EN ? "Resume Chapter →" : "继续阅读 →") +
          '</a>' +
        '</div>' +
      '</div>';

    if (slot) {
      if (!slot.innerHTML.trim()) slot.innerHTML = html;
      return;
    }
    var main = document.querySelector(".main");
    if (main && !main.querySelector(".omni-resume-banner")) {
      var wrap = document.createElement("div");
      wrap.innerHTML = html;
      if (wrap.firstChild) main.insertBefore(wrap.firstChild, main.firstChild);
    }
  }

  /* ---------------- 3. Theme, 3-Tier Reading Depth & Proof Toggle ---------------- */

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

  function normalizeContentZoom(value) {
    var n = parseInt(String(value == null ? "" : value), 10);
    if (!isFinite(n)) return 100;
    if (n < ZOOM_MIN) n = ZOOM_MIN;
    if (n > ZOOM_MAX) n = ZOOM_MAX;
    var best = ZOOM_LEVELS[0];
    var bestDist = Math.abs(n - best);
    for (var i = 1; i < ZOOM_LEVELS.length; i++) {
      var d = Math.abs(n - ZOOM_LEVELS[i]);
      if (d < bestDist) {
        best = ZOOM_LEVELS[i];
        bestDist = d;
      }
    }
    return best;
  }

  function getContentZoom() {
    var attr = document.documentElement.dataset.contentZoom;
    if (attr) return normalizeContentZoom(attr);
    try {
      var saved = localStorage.getItem(ZOOM_KEY);
      if (saved) return normalizeContentZoom(saved);
    } catch (_e) {}
    return 100;
  }

  function syncZoomControlsUI(pct) {
    var isMin = pct <= ZOOM_MIN;
    var isMax = pct >= ZOOM_MAX;
    document.querySelectorAll("[data-zoom-reset]").forEach(function (btn) {
      btn.textContent = pct + "%";
      btn.setAttribute(
        "aria-label",
        IS_EN
          ? ("Content zoom " + pct + "%, click to reset to 100%")
          : ("当前页面缩放 " + pct + "%，点击重置为 100%")
      );
    });
    document.querySelectorAll("[data-zoom-step]").forEach(function (btn) {
      var step = parseInt(btn.getAttribute("data-zoom-step") || "0", 10);
      btn.disabled = (step < 0 && isMin) || (step > 0 && isMax);
    });
  }

  function applyContentZoom(pct, persist, announce) {
    var z = normalizeContentZoom(pct);
    var docEl = document.documentElement;
    if (z === 100) {
      delete docEl.dataset.contentZoom;
      docEl.style.removeProperty("--omni-content-zoom");
    } else {
      docEl.dataset.contentZoom = String(z);
      docEl.style.setProperty("--omni-content-zoom", String(z / 100));
    }
    if (persist) {
      try {
        if (z === 100) localStorage.removeItem(ZOOM_KEY);
        else localStorage.setItem(ZOOM_KEY, String(z));
      } catch (_e) {}
    }
    syncZoomControlsUI(z);
    scheduleFitWideDisplayMath();
    redrawAllWaveforms();
    try {
      window.dispatchEvent(new CustomEvent("omni:content-zoom", { detail: { zoom: z } }));
    } catch (_e) {}
    if (announce) {
      showToast(IS_EN ? ("Content zoom: " + z + "%") : ("内容整体缩放：" + z + "%"));
    }
    return z;
  }

  function stepContentZoom(delta, announce) {
    var cur = getContentZoom();
    var idx = ZOOM_LEVELS.indexOf(cur);
    if (idx < 0) idx = ZOOM_LEVELS.indexOf(100);
    var nextIdx = Math.max(0, Math.min(ZOOM_LEVELS.length - 1, idx + (delta > 0 ? 1 : -1)));
    return applyContentZoom(ZOOM_LEVELS[nextIdx], true, announce !== false);
  }

  var depthAnnotated = false;

  function annotateReadingDepthBlocks() {
    if (depthAnnotated) return;
    depthAnnotated = true;
    var content = document.querySelector(".main .content, .content");
    if (!content) return;

    var deltaRe = /LLM\s*工程师快速差分通道|Skip-to-Audio-Delta|LLM\s+Engineer.*Delta|Audio-Delta\s+Fast\s+Track|Fast\s+Delta\s+Lane/i;
    var basicLeadRe = /^(?:前置与阅读指引|基础概念回顾|零基础|生活类比|一句话直觉|物理直觉|直觉类比|Prerequisites|Reading Guide|Basic Recap|Intuition|Quick Recap)/i;

    var quotes = content.querySelectorAll("blockquote");
    for (var i = 0; i < quotes.length; i++) {
      var bq = quotes[i];
      var text = (bq.textContent || "").trim();
      var lead = bq.querySelector("strong");
      var leadTxt = lead ? (lead.textContent || "").trim() : text.slice(0, 60);
      if (bq.dataset.deltaCard === "1" || bq.classList.contains("callout-delta") || deltaRe.test(text.slice(0, 120))) {
        bq.classList.add("omni-delta-card");
        bq.dataset.depthRole = "delta";
        bq.setAttribute("data-delta-badge", IS_EN ? "LLM ENGINEER AUDIO-DELTA" : "LLM 工程师 AUDIO-DELTA 通道");
        continue;
      }
      if (bq.dataset.level === "basic" || bq.dataset.tier === "L1" ||
          bq.classList.contains("callout-intuition") || bq.classList.contains("callout-guide") ||
          basicLeadRe.test(leadTxt)) {
        attachDeltaBasicToggle(bq, leadTxt);
      }
    }

    content.querySelectorAll('[data-level="basic"], [data-tier="L1"]').forEach(function (el) {
      if (el.dataset.depthRole === "delta" || el.dataset.deltaBasicBound === "1") return;
      attachDeltaBasicToggle(el, el.getAttribute("data-title") || "");
    });
  }

  function attachDeltaBasicToggle(el, labelHint) {
    if (!el || el.dataset.deltaBasicBound === "1" || !el.parentNode) return;
    el.dataset.deltaBasicBound = "1";
    el.dataset.depthRole = "basic";
    el.classList.add("is-delta-hidden-basic");

    var shortLbl = String(labelHint || "").replace(/[：:]+$/, "").trim();
    if (shortLbl.length > 36) shortLbl = shortLbl.slice(0, 36) + "…";
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "delta-basic-toggle";
    btn.setAttribute("aria-expanded", "false");
    var closedTxt = IS_EN
      ? ("Basic recap collapsed" + (shortLbl ? " (" + shortLbl + ")" : "") + " · Click to expand")
      : ("已折叠基础概念回顾" + (shortLbl ? "（" + shortLbl + "）" : "") + " · 点击按需展开");
    var openTxt = IS_EN
      ? ("Hide basic recap" + (shortLbl ? " (" + shortLbl + ")" : ""))
      : ("收起基础概念回顾" + (shortLbl ? "（" + shortLbl + "）" : ""));
    btn.innerHTML = '<span>' + escHtml(closedTxt) + '</span><span>▸</span>';
    btn.addEventListener("click", function () {
      var opened = el.classList.toggle("is-delta-user-open");
      btn.setAttribute("aria-expanded", String(opened));
      btn.innerHTML = '<span>' + escHtml(opened ? openTxt : closedTxt) + '</span><span>' + (opened ? "▾" : "▸") + "</span>";
      if (opened) reflowMath(el);
    });
    el.parentNode.insertBefore(btn, el);
  }

  function ensureReadingDepthBar() {
    if (document.querySelector(".reading-depth-bar")) return;
    var toolsInline = document.querySelector(".page-tools-inline");
    if (!toolsInline || !toolsInline.parentNode) return;

    var bar = document.createElement("div");
    bar.className = "page-tools-bar";
    bar.setAttribute("role", "region");
    bar.setAttribute("aria-label", IS_EN ? "Reading depth and page tools" : "阅读深度与页面工具");
    bar.innerHTML =
      '<div class="reading-depth-bar">' +
        '<span class="reading-depth-label">' + escHtml(IS_EN ? "Reading Depth" : "阅读深度") + "</span>" +
        '<div class="depth-capsule" role="radiogroup" aria-label="' + escHtml(IS_EN ? "Select reading depth tier" : "切换阅读深度档位") + '">' +
          '<button type="button" class="depth-pill" role="radio" data-reading-depth="beginner" aria-checked="false">' + escHtml(IS_EN ? "Foundations" : "零基础精读") + "</button>" +
          '<button type="button" class="depth-pill" role="radio" data-reading-depth="delta" aria-checked="false">' + escHtml(IS_EN ? "LLM Delta" : "LLM 工程师 Delta") + "</button>" +
          '<button type="button" class="depth-pill is-active" role="radio" data-reading-depth="full" aria-checked="true">' + escHtml(IS_EN ? "Full Research" : "研究全量") + "</button>" +
        "</div>" +
      "</div>";
    toolsInline.parentNode.insertBefore(bar, toolsInline);
    bar.appendChild(toolsInline);

    var banner = document.querySelector(".beginner-banner");
    if (banner) {
      banner.classList.add("depth-banner");
      var span = banner.querySelector("span");
      if (span && !span.classList.contains("depth-banner-text")) {
        span.classList.add("depth-banner-text");
      }
    }
  }

  function applyReadingDepth(depth, persist) {
    var mode = (depth === "beginner" || depth === "delta" || depth === "full") ? depth : "full";
    annotateReadingDepthBlocks();
    document.documentElement.dataset.readingDepth = mode;
    document.documentElement.classList.toggle("beginner-mode", mode === "beginner");

    var st = loadProgressState();
    st.readingDepth = mode;
    if (persist) saveProgressState();

    document.querySelectorAll("button[data-reading-depth], .depth-pill[data-reading-depth]").forEach(function (btn) {
      var active = btn.getAttribute("data-reading-depth") === mode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", String(active));
    });

    document.querySelectorAll("[data-toggle-beginner]").forEach(function (btn) {
      var on = mode === "beginner";
      btn.setAttribute("aria-pressed", String(on));
      btn.textContent = IS_EN
        ? (on ? "Full Mode" : "Beginner")
        : (on ? "完整推导" : "新手模式");
    });

    var bannerTxt = document.querySelector(".depth-banner .depth-banner-text, .beginner-banner span");
    if (bannerTxt) {
      if (mode === "beginner") {
        bannerTxt.textContent = IS_EN
          ? "Foundations mode active: advanced proofs and extended readings are collapsed."
          : "当前为「零基础精读」模式：已折叠高阶推导证明与进阶延伸块，可随时切换深度。";
      } else if (mode === "delta") {
        bannerTxt.textContent = IS_EN
          ? "LLM Engineer Audio-Delta mode active: Audio-Delta cards are spotlighted and basic recaps are collapsed."
          : "当前为「LLM 工程师 Delta」模式：已高亮每章顶部 Audio-Delta 差分通道并折叠基础概念回顾。";
      }
    }

    if (mode === "beginner") {
      document.querySelectorAll("details.details-proof, details.details-reading, details.details-script").forEach(function (d) {
        d.open = false;
      });
    } else if (mode === "delta") {
      document.querySelectorAll(".is-delta-hidden-basic").forEach(function (el) {
        el.classList.remove("is-delta-user-open");
      });
      document.querySelectorAll(".delta-basic-toggle").forEach(function (btn) {
        btn.setAttribute("aria-expanded", "false");
      });
    } else if (mode === "full") {
      document.querySelectorAll(".beginner-force-show").forEach(function (el) {
        el.classList.remove("beginner-force-show");
      });
      if (persist) {
        document.querySelectorAll("details.details-proof, details.details-reading, details.details-keystep").forEach(function (d) {
          d.open = true;
        });
        reflowMath();
      }
    }
  }

  function applyBeginnerMode(enabled, persist) {
    applyReadingDepth(enabled ? "beginner" : "full", persist);
  }

  function resolveInitialReadingMode() {
    try {
      var saved = localStorage.getItem(READING_MODE_KEY);
      if (saved === "compact" || saved === "full") return saved;
    } catch (_e) {}
    var htmlMode = document.documentElement.dataset.readingMode;
    if (htmlMode === "compact" || htmlMode === "full") return htmlMode;
    try {
      var rawProg = localStorage.getItem(PROGRESS_KEY);
      if (rawProg) {
        var parsed = JSON.parse(rawProg);
        if (parsed && parsed.readingDepth === "full") return "full";
      }
    } catch (_e) {}
    return "compact";
  }

  function applyReadingMode(mode, persist) {
    var nextMode = mode === "full" ? "full" : "compact";
    var isFull = nextMode === "full";
    document.documentElement.dataset.readingMode = nextMode;
    if (persist) {
      try { localStorage.setItem(READING_MODE_KEY, nextMode); } catch (_e) {}
    }

    document.querySelectorAll("[data-toggle-reading-mode]").forEach(function (btn) {
      btn.setAttribute("data-mode", nextMode);
      btn.setAttribute("aria-pressed", String(isFull));
      btn.setAttribute(
        "aria-label",
        IS_EN
          ? (isFull
              ? "Toggle reading mode: currently Full (all math deep-dives expanded); click for Compact"
              : "Toggle reading mode: currently Compact (skippable math deep-dives collapsed); click for Full")
          : (isFull
              ? "切换阅读模式：当前为完整展开（已展开全部数学深潜与选修块），点击切至精简阅读"
              : "切换阅读模式：当前为精简阅读（已收起数学深潜块），点击切至完整展开")
      );
    });

    var skipDetails = document.querySelectorAll('details[data-skip-tier="math-skip"], details[data-skip-tier="elective"]');
    var openedAny = false;
    for (var i = 0; i < skipDetails.length; i++) {
      var d = skipDetails[i];
      if (d.open !== isFull) {
        d.open = isFull;
        if (isFull) openedAny = true;
      }
    }
    if (openedAny) {
      reflowMath();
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
    if (targetOpen && document.documentElement.dataset.readingDepth === "beginner") {
      applyReadingDepth("full", true);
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

  /* ---------------- 4. Dark Left Rail Accordion Sidebar & Track-Aware Pager ---------------- */

  var sidebarUi = {
    selectEl: null,
    countEl: null,
    fillEl: null,
    hasExternalSlot: false,
    groups: []
  };

  function refreshSidebarTrackUI() {
    var track = getActiveTrackObj();
    var trackSet = Object.create(null);
    for (var i = 0; i < track.chapters.length; i++) {
      trackSet[track.chapters[i]] = true;
    }
    var doneInTrack = 0;
    for (var j = 0; j < track.chapters.length; j++) {
      if (isChapterCompleted(track.chapters[j])) doneInTrack++;
    }
    var totalInTrack = track.chapters.length || 1;
    var pct = Math.round((doneInTrack / totalInTrack) * 100);

    if (sidebarUi.selectEl && sidebarUi.selectEl.value !== track.id) {
      sidebarUi.selectEl.value = track.id;
    }
    if (sidebarUi.countEl) {
      sidebarUi.countEl.textContent = IS_EN
        ? ("Done " + doneInTrack + " / " + totalInTrack)
        : ("已完成 " + doneInTrack + " / " + totalInTrack);
    }
    if (sidebarUi.fillEl) {
      sidebarUi.fillEl.style.width = pct + "%";
    }

    var isFocusedTrack = !isTrackFull(track);
    var externalSlotManaged = Boolean(sidebarUi.hasExternalSlot);
    document.querySelectorAll(".sidebar .nav-list a[data-chapter-key]").forEach(function (a) {
      var key = a.dataset.chapterKey || "";
      var inTrack = Boolean(trackSet[key]);
      var done = isChapterCompleted(key);
      var badges = a.querySelector(".nav-link-badges");
      if (!badges) return;
      var html = "";
      if (inTrack && isFocusedTrack) {
        html += '<span class="nav-track-dot" title="' + escHtml(IS_EN ? "Required in active track" : "当前轨道必读") + '" aria-label="' + escHtml(IS_EN ? "Track required" : "轨道必读") + '"></span>';
      }
      if (done && !externalSlotManaged) {
        html += '<span class="nav-done-badge" title="' + escHtml(IS_EN ? "Mastered" : "已掌握") + '" aria-label="' + escHtml(IS_EN ? "Completed" : "已读") + '">✓</span>';
      }
      badges.innerHTML = html;
      a.classList.toggle("nav-link-dim", !externalSlotManaged && isFocusedTrack && !inTrack && isTrackableChapterKey(key));
    });

    for (var g = 0; g < sidebarUi.groups.length; g++) {
      var grp = sidebarUi.groups[g];
      if (!grp.metaEl) continue;
      var total = grp.chapterKeys.length;
      var doneCnt = 0;
      for (var c = 0; c < total; c++) {
        if (isChapterCompleted(grp.chapterKeys[c])) doneCnt++;
      }
      grp.metaEl.textContent = total > 0 ? (doneCnt + "/" + total) : String(grp.linkCount);
    }
  }

  function initAccordionSidebar() {
    var nav = document.querySelector(".sidebar .sidebar-nav, .rail .sidebar-nav");
    if (!nav || nav.dataset.accordionReady === "1") return;
    nav.dataset.accordionReady = "1";

    var prefix = getSiteRootPrefix();
    var curPage = getCurrentPageKey();

    // Mobile-only 5-tab quick links (when <= 640px hides topbar links)
    var mobileTabs = document.createElement("div");
    mobileTabs.className = "sidebar-mobile-tabs";
    mobileTabs.setAttribute("aria-label", IS_EN ? "Quick navigation" : "快捷导航");
    var tabs = IS_EN
      ? [
          ["index.html", "Home"],
          ["00_overview.html", "Syllabus"],
          ["labs.html", "Labs"],
          ["ecosystem.html", "Ecosystem"],
          ["glossary.html", "Glossary"]
        ]
      : [
          ["index.html", "首页"],
          ["00_overview.html", "课程大纲"],
          ["labs.html", "实验室"],
          ["ecosystem.html", "生态选型"],
          ["glossary.html", "术语问答"]
        ];
    mobileTabs.innerHTML = tabs.map(function (t) {
      var cls = curPage === t[0] ? ' class="is-active"' : "";
      return '<a href="' + escHtml(prefix + t[0]) + '"' + cls + ">" + escHtml(t[1]) + "</a>";
    }).join("");
    nav.insertBefore(mobileTabs, nav.firstChild);

    // Top Track Selector & Live Progress Bar: reuse [data-sidebar-track-slot] when present to avoid dual conflicting track UI
    var externalTrackSlot = nav.querySelector("[data-sidebar-track-slot]");
    sidebarUi.hasExternalSlot = Boolean(externalTrackSlot);
    if (!externalTrackSlot) {
      var tracksMap = getTracksMap();
      var trackOptionHtml = Object.keys(tracksMap).map(function (tid) {
        var tr = tracksMap[tid];
        return '<option value="' + escHtml(tr.id) + '">' + escHtml(IS_EN ? tr.labelEn : tr.labelZh) + "</option>";
      }).join("");
      var widget = document.createElement("div");
      widget.className = "sidebar-track-widget";
      widget.innerHTML =
        '<div class="sidebar-track-head">' +
          '<label class="sidebar-track-label" for="omni-sidebar-track-select">' + escHtml(IS_EN ? "Guided Track" : "学习轨道") + "</label>" +
          '<span class="sidebar-track-count">0 / 0</span>' +
        "</div>" +
        '<select id="omni-sidebar-track-select" class="sidebar-track-select" aria-label="' + escHtml(IS_EN ? "Select guided study track" : "选择学习轨道") + '">' +
          trackOptionHtml +
        "</select>" +
        '<div class="sidebar-progress-track" aria-hidden="true"><div class="sidebar-progress-fill"></div></div>' +
        '<div class="sidebar-track-legend">' +
          '<span class="sidebar-legend-item"><span class="nav-track-dot"></span> ' + escHtml(IS_EN ? "Track stop" : "轨道必读") + "</span>" +
          '<span class="sidebar-legend-item"><span class="nav-done-badge">✓</span> ' + escHtml(IS_EN ? "Mastered" : "已掌握") + "</span>" +
        "</div>";
      nav.insertBefore(widget, mobileTabs.nextSibling);

      sidebarUi.selectEl = widget.querySelector(".sidebar-track-select");
      sidebarUi.countEl = widget.querySelector(".sidebar-track-count");
      sidebarUi.fillEl = widget.querySelector(".sidebar-progress-fill");
      sidebarUi.selectEl.addEventListener("change", function () {
        setActiveTrack(sidebarUi.selectEl.value, false);
      });
    }

    // Support both semantic <details class="nav-group" data-vol="vol0..vol8"> and legacy .nav-part + ul.nav-list
    var groups = [];
    var nativeDetailsGroups = Array.prototype.slice.call(nav.querySelectorAll(":scope > details.nav-group"));
    if (nativeDetailsGroups.length > 0) {
      for (var dIdx = 0; dIdx < nativeDetailsGroups.length; dIdx++) {
        var det = nativeDetailsGroups[dIdx];
        var detLinks = det.querySelectorAll(".nav-list a");
        var detKeys = [];
        for (var dk = 0; dk < detLinks.length; dk++) {
          var da = detLinks[dk];
          var dKey = normalizeChapterHrefKey(da.getAttribute("href"));
          if (dKey && isTrackableChapterKey(dKey)) {
            da.dataset.chapterKey = dKey;
            detKeys.push(dKey);
          }
          if (!da.querySelector(".nav-link-text")) {
            var dRawLabel = (da.textContent || "").trim();
            da.innerHTML =
              '<span class="nav-link-text">' + escHtml(dRawLabel) + "</span>" +
              '<span class="nav-link-badges"></span>';
          }
        }
        groups.push({
          el: det,
          btn: det.querySelector(":scope > summary"),
          ul: det.querySelector(".nav-list"),
          metaEl: det.querySelector(".nav-part-meta"),
          chapterKeys: detKeys,
          linkCount: detLinks.length
        });
      }
      sidebarUi.groups = groups;
      refreshSidebarTrackUI();
      return;
    }

    // Legacy path: convert each .nav-part + ul.nav-list pair into a collapsible accordion group
    var partHeaders = Array.prototype.slice.call(nav.querySelectorAll(":scope > .nav-part"));
    var activeGroupIdx = -1;

    for (var i = 0; i < partHeaders.length; i++) {
      var header = partHeaders[i];
      var ul = header.nextElementSibling;
      if (!ul || ul.tagName !== "UL" || !ul.classList.contains("nav-list")) continue;

      var groupEl = document.createElement("div");
      groupEl.className = "nav-group";

      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "nav-part-btn";
      var titleTxt = (header.textContent || "").trim();
      btn.innerHTML =
        '<span class="nav-part-title">' + escHtml(titleTxt) + "</span>" +
        '<span class="nav-part-right">' +
          '<span class="nav-part-meta"></span>' +
          '<span class="nav-part-chevron" aria-hidden="true">▸</span>' +
        "</span>";

      var chapterKeys = [];
      var links = ul.querySelectorAll(":scope > li > a");
      var containsActive = false;
      for (var k = 0; k < links.length; k++) {
        var a = links[k];
        if (a.classList.contains("active")) containsActive = true;
        var key = normalizeChapterHrefKey(a.getAttribute("href"));
        if (key && isTrackableChapterKey(key)) {
          a.dataset.chapterKey = key;
          chapterKeys.push(key);
        }
        if (!a.querySelector(".nav-link-text")) {
          var rawLabel = (a.textContent || "").trim();
          a.innerHTML =
            '<span class="nav-link-text">' + escHtml(rawLabel) + "</span>" +
            '<span class="nav-link-badges"></span>';
        }
      }
      if (containsActive) activeGroupIdx = groups.length;

      header.parentNode.insertBefore(groupEl, header);
      groupEl.appendChild(btn);
      groupEl.appendChild(ul);
      header.remove();

      var grpObj = {
        el: groupEl,
        btn: btn,
        ul: ul,
        metaEl: btn.querySelector(".nav-part-meta"),
        chapterKeys: chapterKeys,
        linkCount: links.length
      };
      groups.push(grpObj);

      (function (gRef) {
        gRef.btn.addEventListener("click", function () {
          var nextOpen = gRef.ul.classList.contains("is-collapsed");
          setGroupOpen(gRef, nextOpen);
        });
      })(grpObj);
    }

    function setGroupOpen(gRef, open) {
      gRef.el.classList.toggle("is-open", open);
      gRef.ul.classList.toggle("is-collapsed", !open);
      gRef.btn.setAttribute("aria-expanded", String(open));
    }

    // Default open: ONLY the group containing the current active page (or first chapter group)
    var defaultIdx = activeGroupIdx;
    if (defaultIdx === -1) {
      for (var m = 0; m < groups.length; m++) {
        if (groups[m].chapterKeys.length > 0) {
          defaultIdx = m;
          break;
        }
      }
      if (defaultIdx === -1 && groups.length > 0) defaultIdx = 0;
    }
    for (var n = 0; n < groups.length; n++) {
      setGroupOpen(groups[n], n === defaultIdx);
    }

    sidebarUi.groups = groups;
    refreshSidebarTrackUI();
  }

  /* ---------------- Chapter Mastery Bar & Track-Aware Pager ---------------- */

  var completionBarEl = null;
  var origPagerCache = null;

  function refreshCompletionBarUI() {
    if (!completionBarEl) return;
    var pageKey = getCurrentPageKey();
    var done = isChapterCompleted(pageKey);
    var track = getActiveTrackObj();
    var doneCnt = 0;
    for (var i = 0; i < track.chapters.length; i++) {
      if (isChapterCompleted(track.chapters[i])) doneCnt++;
    }
    completionBarEl.classList.toggle("is-completed", done);
    var btn = completionBarEl.querySelector(".omni-complete-btn");
    var meta = completionBarEl.querySelector(".omni-complete-meta");
    if (btn) {
      btn.classList.toggle("is-done", done);
      btn.setAttribute("aria-pressed", String(done));
      btn.textContent = IS_EN
        ? (done ? "✓ Chapter Mastered (Undo)" : "Mark Chapter Mastered ✓")
        : (done ? "✓ 本章已掌握（点击撤销）" : "标记本章已掌握 ✓");
    }
    if (meta) {
      var trName = IS_EN ? track.shortEn : track.shortZh;
      meta.innerHTML = IS_EN
        ? ("<strong>" + escHtml(trName) + "</strong> · Progress: <strong>" + doneCnt + " / " + track.chapters.length + "</strong> stops" + (done ? " · Completed" : " · Auto-marks at 80% scroll"))
        : ("<strong>" + escHtml(trName) + "</strong> · 当前进度：<strong>" + doneCnt + " / " + track.chapters.length + " 站</strong>" + (done ? " · 本章已计入完成" : " · 滚过 80% 或手动点击记入进度"));
    }
  }

  function initChapterCompletionBar() {
    var pageKey = getCurrentPageKey();
    if (!isTrackableChapterKey(pageKey)) return;
    var pager = document.querySelector(".main .pager, nav.pager");
    var anchorTarget = pager || document.querySelector(".main .footer-meta");
    if (!anchorTarget || !anchorTarget.parentNode) return;
    if (document.querySelector(".omni-chapter-complete-bar")) return;

    var bar = document.createElement("div");
    bar.className = "omni-chapter-complete-bar";
    bar.setAttribute("role", "region");
    bar.setAttribute("aria-label", IS_EN ? "Chapter mastery status" : "本章学习进度");
    bar.innerHTML =
      '<div class="omni-complete-meta"></div>' +
      '<button type="button" class="omni-complete-btn" aria-pressed="false"></button>';
    anchorTarget.parentNode.insertBefore(bar, anchorTarget);
    completionBarEl = bar;

    bar.querySelector(".omni-complete-btn").addEventListener("click", function () {
      var nowDone = !isChapterCompleted(pageKey);
      setChapterCompleted(pageKey, nowDone, false);
    });
    refreshCompletionBarUI();
  }

  function updateTrackAwarePager() {
    var pager = document.querySelector(".main .pager, nav.pager");
    if (!pager) return;
    var pageKey = getCurrentPageKey();
    if (pageKey.indexOf("research/") === 0) return;

    if (!origPagerCache) {
      var origLinks = Array.prototype.slice.call(pager.querySelectorAll("a"));
      var origPrev = null;
      var origNext = null;
      for (var i = 0; i < origLinks.length; i++) {
        var txt = (origLinks[i].textContent || "").trim();
        var href = origLinks[i].getAttribute("href") || "";
        if (txt.indexOf("←") !== -1) origPrev = { href: href, text: txt };
        else if (txt.indexOf("→") !== -1) origNext = { href: href, text: txt };
        else if (!origPrev && i === 0) origPrev = { href: href, text: txt };
        else origNext = { href: href, text: txt };
      }
      origPagerCache = { prev: origPrev, next: origNext, rawHtml: pager.innerHTML };
    }

    var track = getActiveTrackObj();
    if (isTrackFull(track)) {
      pager.innerHTML = origPagerCache.rawHtml;
      return;
    }

    var list = track.chapters;
    var idx = list.indexOf(pageKey);
    var trackShort = IS_EN ? track.shortEn : track.shortZh;
    var prefix = getSiteRootPrefix();

    var prevTrack = null;
    var nextTrack = null;
    if (idx !== -1) {
      if (idx > 0) prevTrack = list[idx - 1];
      if (idx < list.length - 1) nextTrack = list[idx + 1];
    } else {
      // Off-track chapter: point reader to the next uncompleted stop on active track
      for (var u = 0; u < list.length; u++) {
        if (!isChapterCompleted(list[u])) {
          nextTrack = list[u];
          break;
        }
      }
      if (!nextTrack && list.length) nextTrack = list[0];
    }

    var leftHtml = '<div class="pager-col pager-col--prev">';
    if (prevTrack) {
      leftHtml +=
        '<a class="pager-track-btn" href="' + escHtml(prefix + prevTrack) + '">' +
          escHtml("← " + (IS_EN ? (trackShort + " Prev: ") : (trackShort + "上一站：")) + getChapterTitle(prevTrack)) +
        "</a>";
    }
    if (origPagerCache.prev && isSafeHref(origPagerCache.prev.href)) {
      leftHtml +=
        '<span class="pager-seq-sub">' +
          escHtml(IS_EN ? "Sequential: " : "顺序上一章：") +
          '<a href="' + escHtml(origPagerCache.prev.href) + '">' + escHtml(origPagerCache.prev.text.replace(/^←\s*/, "")) + "</a>" +
        "</span>";
    }
    leftHtml += "</div>";

    var rightHtml = '<div class="pager-col pager-col--next">';
    if (nextTrack) {
      var nextLabel = idx === -1
        ? (IS_EN ? ("Return to " + trackShort + ": ") : ("回到" + trackShort + "下一站："))
        : (IS_EN ? (trackShort + " Next: ") : (trackShort + "下一站："));
      rightHtml +=
        '<a class="pager-track-btn" href="' + escHtml(prefix + nextTrack) + '">' +
          escHtml(nextLabel + getChapterTitle(nextTrack) + " →") +
        "</a>";
    } else if (idx === list.length - 1) {
      var allTracks = getTracksMap();
      var totalStops = list.length;
      var trackLabel = IS_EN
        ? (track.labelEn || track.shortEn || track.id)
        : (track.labelZh || track.shortZh || track.id);
      var finishHref = prefix + "ecosystem.html";
      var finishText = "";
      if (track.id === "zero_ramp" && allTracks.llm_builder) {
        var nextBuilder = allTracks.llm_builder;
        finishHref = prefix + "00_overview.html?track=" + encodeURIComponent(nextBuilder.id);
        finishText = IS_EN
          ? ("Completed all " + totalStops + " stops (" + trackLabel + ") · Next: " + (nextBuilder.shortEn || nextBuilder.labelEn) + " →")
          : ("已完成「" + trackLabel + "」全部 " + totalStops + " 站 · 进阶 " + (nextBuilder.shortZh || nextBuilder.labelZh) + " →");
      } else if (pageKey === "ecosystem.html" && allTracks.full_research) {
        var fullTr = allTracks.full_research;
        finishHref = prefix + "00_overview.html?track=" + encodeURIComponent(fullTr.id);
        finishText = IS_EN
          ? ("Completed all " + totalStops + " stops (" + trackLabel + ") · Explore " + (fullTr.shortEn || fullTr.labelEn) + " →")
          : ("已完成「" + trackLabel + "」全部 " + totalStops + " 站 · 探索" + (fullTr.shortZh || fullTr.labelZh) + " →");
      } else {
        finishText = IS_EN
          ? ("Completed all " + totalStops + " stops (" + trackLabel + ") · Open Ecosystem & Selection →")
          : ("已完成「" + trackLabel + "」全部 " + totalStops + " 站 · 前往生态选型 →");
      }
      rightHtml += '<a class="pager-track-btn" href="' + escHtml(finishHref) + '">' + escHtml(finishText) + "</a>";
    }
    if (origPagerCache.next && isSafeHref(origPagerCache.next.href)) {
      rightHtml +=
        '<span class="pager-seq-sub">' +
          escHtml(IS_EN ? "Sequential: " : "顺序下一章：") +
          '<a href="' + escHtml(origPagerCache.next.href) + '">' + escHtml(origPagerCache.next.text.replace(/\s*→$/, "")) + "</a>" +
        "</span>";
    }
    rightHtml += "</div>";

    pager.innerHTML = leftHtml + rightHtml;
  }

  /* ---------------- 5. 3px Reading Progress Bar + Section ScrollSpy ---------------- */

  function initReadingProgressAndScrollSpy() {
    var progressHost = document.createElement("div");
    progressHost.className = "omni-read-progress";
    progressHost.setAttribute("aria-hidden", "true");
    progressHost.innerHTML = '<div class="omni-read-progress-bar"></div>';
    document.body.appendChild(progressHost);
    var progressFill = progressHost.querySelector(".omni-read-progress-bar");

    var content = document.querySelector(".main .content, .content");
    var headings = content ? Array.prototype.slice.call(content.querySelectorAll("h2[id], h3[id]")) : [];
    var tocLinks = Array.prototype.slice.call(document.querySelectorAll(".sidebar .toc-sub a[href^='#']"));
    var tocMap = Object.create(null);
    for (var t = 0; t < tocLinks.length; t++) {
      var hid = (tocLinks[t].getAttribute("href") || "").slice(1);
      if (hid) tocMap[hid] = tocLinks[t];
    }

    var spyBar = null;
    var spyText = null;
    var spyPct = null;
    var spySelect = null;
    var topbar = document.querySelector(".site-topbar");
    if (headings.length >= 2 && topbar && topbar.parentNode) {
      spyBar = document.createElement("div");
      spyBar.className = "omni-scrollspy-bar is-hidden";
      spyBar.setAttribute("aria-label", IS_EN ? "Current section" : "当前阅读小节");
      var opts = headings.map(function (h) {
        var prefix = h.tagName === "H3" ? "· " : "";
        return '<option value="' + escHtml(h.id) + '">' + escHtml(prefix + (h.textContent || "").trim()) + "</option>";
      }).join("");
      spyBar.innerHTML =
        '<div class="omni-scrollspy-current">' +
          '<span class="omni-scrollspy-dot" aria-hidden="true"></span>' +
          '<span class="omni-scrollspy-text"></span>' +
        "</div>" +
        '<div class="omni-scrollspy-right">' +
          '<span class="omni-scrollspy-pct">0%</span>' +
          '<select class="omni-scrollspy-select" aria-label="' + escHtml(IS_EN ? "Jump to section" : "快速跳转小节") + '">' + opts + "</select>" +
        "</div>";
      topbar.parentNode.insertBefore(spyBar, topbar.nextSibling);
      spyText = spyBar.querySelector(".omni-scrollspy-text");
      spyPct = spyBar.querySelector(".omni-scrollspy-pct");
      spySelect = spyBar.querySelector(".omni-scrollspy-select");
      spySelect.addEventListener("change", function () {
        if (spySelect.value) jumpToTarget(spySelect.value);
      });
    }

    var pageKey = getCurrentPageKey();
    var h1 = document.querySelector(".main h1, .content h1");
    var scrollRaf = 0;
    var lastRecordedPct = -1;
    var autoCompleted = isChapterCompleted(pageKey);
    var activeHeadingId = "";

    function updateOnScroll() {
      scrollRaf = 0;
      var docEl = document.documentElement;
      var scrollTop = window.scrollY || docEl.scrollTop || 0;
      var maxScroll = Math.max(1, docEl.scrollHeight - window.innerHeight);
      var ratio = Math.max(0, Math.min(1, scrollTop / maxScroll));
      var pct = Math.round(ratio * 100);
      progressFill.style.transform = "scaleX(" + ratio.toFixed(4) + ")";

      if (spyPct) spyPct.textContent = pct + "%";

      // Record lastVisited progress periodically
      if (Math.abs(pct - lastRecordedPct) >= 10) {
        lastRecordedPct = pct;
        recordLastVisited(pct);
      }

      // Auto-mark chapter mastered once reader genuinely scrolls past 80%
      if (!autoCompleted && scrollTop > 160 && pct >= 80 && isTrackableChapterKey(pageKey)) {
        autoCompleted = true;
        setChapterCompleted(pageKey, true, true);
        showToast(IS_EN
          ? "Reached 80% — chapter marked mastered ✓"
          : "已读过 80%，自动标记本章已掌握 ✓");
      }

      if (headings.length) {
        var topOffset = (topbar ? topbar.offsetHeight : 54) + 52;
        var current = headings[0];
        for (var i = 0; i < headings.length; i++) {
          var rect = headings[i].getBoundingClientRect();
          if (rect.top <= topOffset) {
            current = headings[i];
          } else {
            break;
          }
        }
        if (current && current.id !== activeHeadingId) {
          activeHeadingId = current.id;
          if (spyText) spyText.textContent = (current.textContent || "").trim();
          if (spySelect && spySelect.value !== current.id) spySelect.value = current.id;
          for (var k = 0; k < tocLinks.length; k++) {
            tocLinks[k].classList.remove("is-scrollspy-active");
          }
          var activeLink = tocMap[current.id];
          if (activeLink) activeLink.classList.add("is-scrollspy-active");
        }
        if (spyBar) {
          var pastH1 = h1 ? (h1.getBoundingClientRect().bottom < (topbar ? topbar.offsetHeight : 52)) : (scrollTop > 220);
          spyBar.classList.toggle("is-hidden", !pastH1);
        }
      }
    }

    window.addEventListener("scroll", function () {
      if (!scrollRaf) scrollRaf = requestAnimationFrame(updateOnScroll);
    }, { passive: true });
    window.addEventListener("resize", function () {
      if (!scrollRaf) scrollRaf = requestAnimationFrame(updateOnScroll);
    }, { passive: true });
    window.addEventListener("pagehide", function () {
      var docEl = document.documentElement;
      var maxScroll = Math.max(1, docEl.scrollHeight - window.innerHeight);
      var pct = Math.round(Math.max(0, Math.min(1, (window.scrollY || 0) / maxScroll)) * 100);
      recordLastVisited(pct);
    });
    updateOnScroll();
  }

  /* ---------------- 6. Zero-Dependency Fullscreen Zoomable Lightbox ---------------- */

  var lightboxState = {
    backdrop: null,
    captionEl: null,
    zoomEl: null,
    stageEl: null,
    mediaWrap: null,
    scale: 1,
    tx: 0,
    ty: 0,
    dragging: false,
    startX: 0,
    startY: 0,
    pinchStartDist: 0,
    pinchStartScale: 1,
    lastTrigger: null
  };

  function applyLightboxTransform() {
    if (!lightboxState.mediaWrap) return;
    lightboxState.mediaWrap.style.transform =
      "translate(" + lightboxState.tx.toFixed(1) + "px, " + lightboxState.ty.toFixed(1) + "px) scale(" + lightboxState.scale.toFixed(3) + ")";
    if (lightboxState.zoomEl) {
      lightboxState.zoomEl.textContent = Math.round(lightboxState.scale * 100) + "%";
    }
  }

  function setLightboxZoom(nextScale) {
    var clamped = Math.max(0.5, Math.min(5, Number(nextScale) || 1));
    lightboxState.scale = clamped;
    if (clamped <= 1.02) {
      lightboxState.tx = 0;
      lightboxState.ty = 0;
    }
    applyLightboxTransform();
  }

  function closeLightbox() {
    if (!lightboxState.backdrop || lightboxState.backdrop.hidden) return;
    lightboxState.backdrop.removeAttribute("aria-modal");
    lightboxState.backdrop.setAttribute("aria-hidden", "true");
    lightboxState.backdrop.hidden = true;
    document.documentElement.classList.remove("omni-search-open");
    if (lightboxState.mediaWrap) lightboxState.mediaWrap.innerHTML = "";
    if (lightboxState.lastTrigger && typeof lightboxState.lastTrigger.focus === "function") {
      try { lightboxState.lastTrigger.focus(); } catch (_e) {}
    }
    lightboxState.lastTrigger = null;
  }

  function ensureLightboxDom() {
    if (lightboxState.backdrop) return lightboxState.backdrop;
    var el = document.createElement("div");
    el.className = "omni-lightbox-backdrop";
    el.setAttribute("role", "dialog");
    el.setAttribute("aria-hidden", "true");
    el.setAttribute("aria-label", IS_EN ? "Image zoom viewer" : "图表全屏缩放灯箱");
    el.hidden = true;
    el.innerHTML =
      '<div class="omni-lightbox-toolbar">' +
        '<div class="omni-lightbox-caption"></div>' +
        '<div class="omni-lightbox-actions">' +
          '<button type="button" class="omni-lb-btn" data-lb-zoom="out" aria-label="' + escHtml(IS_EN ? "Zoom out" : "缩小") + '">−</button>' +
          '<span class="omni-lb-zoom-readout">100%</span>' +
          '<button type="button" class="omni-lb-btn" data-lb-zoom="in" aria-label="' + escHtml(IS_EN ? "Zoom in" : "放大") + '">+</button>' +
          '<button type="button" class="omni-lb-btn" data-lb-zoom="reset" aria-label="' + escHtml(IS_EN ? "Reset zoom" : "重置比例") + '">1:1</button>' +
          '<button type="button" class="omni-lb-btn" data-lb-close aria-label="' + escHtml(IS_EN ? "Close viewer" : "关闭灯箱") + '">✕</button>' +
        "</div>" +
      "</div>" +
      '<div class="omni-lightbox-stage">' +
        '<div class="omni-lightbox-media-wrap"></div>' +
      "</div>" +
      '<div class="omni-lightbox-hint">' +
        escHtml(IS_EN ? "Scroll or pinch to zoom · Drag to pan · Double-click to toggle 2.2× · Esc or click backdrop to close" : "滚轮或双指缩放 · 拖拽平移 · 双击切换 2.2× · 按 Esc 或点击暗色遮罩关闭") +
      "</div>";
    document.body.appendChild(el);

    lightboxState.backdrop = el;
    lightboxState.captionEl = el.querySelector(".omni-lightbox-caption");
    lightboxState.zoomEl = el.querySelector(".omni-lb-zoom-readout");
    lightboxState.stageEl = el.querySelector(".omni-lightbox-stage");
    lightboxState.mediaWrap = el.querySelector(".omni-lightbox-media-wrap");

    el.querySelector('[data-lb-zoom="out"]').addEventListener("click", function () {
      setLightboxZoom(lightboxState.scale / 1.25);
    });
    el.querySelector('[data-lb-zoom="in"]').addEventListener("click", function () {
      setLightboxZoom(lightboxState.scale * 1.25);
    });
    el.querySelector('[data-lb-zoom="reset"]').addEventListener("click", function () {
      lightboxState.tx = 0;
      lightboxState.ty = 0;
      setLightboxZoom(1);
    });
    el.querySelector("[data-lb-close]").addEventListener("click", closeLightbox);

    var stage = lightboxState.stageEl;
    stage.addEventListener("click", function (e) {
      if (e.target === stage) closeLightbox();
    });
    stage.addEventListener("dblclick", function (e) {
      e.preventDefault();
      if (lightboxState.scale > 1.2) {
        lightboxState.tx = 0;
        lightboxState.ty = 0;
        setLightboxZoom(1);
      } else {
        setLightboxZoom(2.2);
      }
    });
    stage.addEventListener("wheel", function (e) {
      e.preventDefault();
      var factor = e.deltaY < 0 ? 1.15 : 0.87;
      setLightboxZoom(lightboxState.scale * factor);
    }, { passive: false });

    stage.addEventListener("pointerdown", function (e) {
      if (e.pointerType === "touch") return;
      if (lightboxState.scale <= 1.02) return;
      lightboxState.dragging = true;
      lightboxState.startX = e.clientX - lightboxState.tx;
      lightboxState.startY = e.clientY - lightboxState.ty;
      stage.classList.add("is-dragging");
      try { stage.setPointerCapture(e.pointerId); } catch (_e) {}
    });
    stage.addEventListener("pointermove", function (e) {
      if (!lightboxState.dragging) return;
      lightboxState.tx = e.clientX - lightboxState.startX;
      lightboxState.ty = e.clientY - lightboxState.startY;
      applyLightboxTransform();
    });
    var endDrag = function () {
      lightboxState.dragging = false;
      stage.classList.remove("is-dragging");
    };
    stage.addEventListener("pointerup", endDrag);
    stage.addEventListener("pointercancel", endDrag);

    // Two-finger pinch-to-zoom & single-finger pan on touch devices
    var touchPan = null;
    stage.addEventListener("touchstart", function (e) {
      if (e.touches.length === 2) {
        touchPan = null;
        var dx = e.touches[0].clientX - e.touches[1].clientX;
        var dy = e.touches[0].clientY - e.touches[1].clientY;
        lightboxState.pinchStartDist = Math.hypot(dx, dy) || 1;
        lightboxState.pinchStartScale = lightboxState.scale;
      } else if (e.touches.length === 1 && lightboxState.scale > 1.02) {
        touchPan = {
          sx: e.touches[0].clientX - lightboxState.tx,
          sy: e.touches[0].clientY - lightboxState.ty
        };
      }
    }, { passive: true });
    stage.addEventListener("touchmove", function (e) {
      if (e.touches.length === 2 && lightboxState.pinchStartDist > 0) {
        e.preventDefault();
        var dx = e.touches[0].clientX - e.touches[1].clientX;
        var dy = e.touches[0].clientY - e.touches[1].clientY;
        var dist = Math.hypot(dx, dy);
        setLightboxZoom(lightboxState.pinchStartScale * (dist / lightboxState.pinchStartDist));
      } else if (e.touches.length === 1 && touchPan) {
        e.preventDefault();
        lightboxState.tx = e.touches[0].clientX - touchPan.sx;
        lightboxState.ty = e.touches[0].clientY - touchPan.sy;
        applyLightboxTransform();
      }
    }, { passive: false });
    stage.addEventListener("touchend", function () {
      lightboxState.pinchStartDist = 0;
      touchPan = null;
    }, { passive: true });

    document.addEventListener("keydown", function (e) {
      if (!lightboxState.backdrop || lightboxState.backdrop.hidden) return;
      if (e.key === "Escape") {
        e.preventDefault();
        closeLightbox();
      } else if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        setLightboxZoom(lightboxState.scale * 1.25);
      } else if (e.key === "-") {
        e.preventDefault();
        setLightboxZoom(lightboxState.scale / 1.25);
      } else if (e.key === "0") {
        e.preventDefault();
        lightboxState.tx = 0;
        lightboxState.ty = 0;
        setLightboxZoom(1);
      }
    });
    return el;
  }

  function openLightboxForElement(el) {
    var backdrop = ensureLightboxDom();
    lightboxState.lastTrigger = el;
    lightboxState.scale = 1;
    lightboxState.tx = 0;
    lightboxState.ty = 0;

    var fig = el.closest ? el.closest("figure, .book-figure") : null;
    var capEl = fig ? fig.querySelector("figcaption") : null;
    var cap = "";
    if (capEl) {
      var capClone = capEl.cloneNode(true);
      var origLinks = capClone.querySelectorAll(".figure-original-link");
      for (var i = 0; i < origLinks.length; i++) {
        if (origLinks[i].parentNode) origLinks[i].parentNode.removeChild(origLinks[i]);
      }
      cap = (capClone.textContent || "").replace(/\s+/g, " ").trim();
    }
    if (!cap) {
      cap = (el.getAttribute("alt") || el.getAttribute("aria-label") || (IS_EN ? "Figure preview" : "图表放大预览"));
    }
    lightboxState.captionEl.textContent = cap;
    lightboxState.mediaWrap.innerHTML = "";

    if (el.tagName === "IMG") {
      var img = document.createElement("img");
      img.src = el.currentSrc || el.getAttribute("src") || "";
      img.alt = el.getAttribute("alt") || cap;
      lightboxState.mediaWrap.appendChild(img);
    } else if (el.tagName && el.tagName.toLowerCase() === "svg") {
      var clone = el.cloneNode(true);
      clone.removeAttribute("class");
      lightboxState.mediaWrap.appendChild(clone);
    }

    applyLightboxTransform();
    backdrop.removeAttribute("aria-hidden");
    backdrop.setAttribute("aria-modal", "true");
    backdrop.hidden = false;
    document.documentElement.classList.add("omni-search-open");
    var closeBtn = backdrop.querySelector("[data-lb-close]");
    if (closeBtn) closeBtn.focus();
  }

  function initImageLightbox() {
    var bindZoomable = function (el) {
      if (!el || el.dataset.omniLightboxBound === "1") return;
      if (el.closest("a, mjx-container, .MathJax, .site-topbar, .sidebar, .omni-lightbox-backdrop")) return;
      el.dataset.omniLightboxBound = "1";
      el.classList.add("omni-zoomable");
      if (!el.hasAttribute("tabindex")) el.setAttribute("tabindex", "0");
      if (!el.getAttribute("title")) {
        el.setAttribute("title", IS_EN ? "Click to open fullscreen zoom" : "点击全屏缩放查看");
      }
      el.addEventListener("click", function (e) {
        e.preventDefault();
        openLightboxForElement(el);
      });
      el.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openLightboxForElement(el);
        }
      });
    };

    document.querySelectorAll(".main .content img, .book-figure img, .content figure img").forEach(bindZoomable);
    document.querySelectorAll(".main .content svg").forEach(function (svg) {
      if (svg.closest("mjx-container, .MathJax, button, .callout-icon, .details-icon")) return;
      var r = svg.getBoundingClientRect();
      var vb = svg.getAttribute("viewBox");
      if ((r.width >= 90 && r.height >= 60) || (vb && !svg.classList.contains("callout-icon") && !svg.classList.contains("details-icon"))) {
        bindZoomable(svg);
      }
    });
  }

  /* ---------------- 7. All-Path ensureArchiveOpenForTarget + MathJax Reflow + Wide Math Fit ---------------- */

  var mathReflowChain = Promise.resolve();
  var mathPendingScopes = [];
  var mathPendingFull = false;
  var mathReflowRaf = 0;
  var mathStartupSettled = false;
  var mathStartupWatched = false;

  var MATH_FIT_MIN_SCALE = 0.76;
  var MATH_FIT_TARGET_TAG_GAP_PX = 16;
  var MATH_FIT_MIN_TAG_GAP_PX = 14;
  var mathFitScheduled = false;
  var mathFitPrinting = false;

  function syncMathScrollHint(container) {
    var atEnd = container.scrollLeft + container.clientWidth >= container.scrollWidth - 2;
    container.classList.toggle("math-scrolled-end", atEnd && container.scrollLeft > 0);
  }

  function measureLabeledEquation(svg) {
    var worst = null;
    var lblSvgs = svg.querySelectorAll('svg[data-labels="true"]');
    for (var i = 0; i < lblSvgs.length; i++) {
      var lblSvg = lblSvgs[i];
      var parentG = lblSvg.parentElement;
      var tblSvg = parentG ? parentG.querySelector(':scope > svg[data-table="true"]') : null;
      if (!tblSvg) continue;
      var bodyRect = tblSvg.getBoundingClientRect();
      var labelRect = lblSvg.getBoundingClientRect();
      if (bodyRect.width <= 0 || labelRect.width <= 0) continue;
      var gap = labelRect.left - bodyRect.right;
      if (!worst || gap < worst.gap) {
        worst = { tblSvg: tblSvg, lblSvg: lblSvg, bodyRect: bodyRect, labelRect: labelRect, gap: gap };
      }
    }
    if (worst) return worst;
    var rows = svg.querySelectorAll('g[data-mml-node="mlabeledtr"]');
    for (var r = 0; r < rows.length; r++) {
      var children = Array.prototype.slice.call(rows[r].children);
      var rects = [];
      for (var c = 0; c < children.length; c++) {
        if (children[c].getAttribute("data-mml-node") !== "mtd") continue;
        var rect = children[c].getBoundingClientRect();
        if (rect.width > 0) rects.push(rect);
      }
      if (rects.length < 2) continue;
      rects.sort(function (a, b) { return a.left - b.left; });
      var lRect = rects[rects.length - 1];
      var bodyLeft = Infinity;
      var bodyRight = -Infinity;
      for (var bIdx = 0; bIdx < rects.length - 1; bIdx++) {
        if (rects[bIdx].left < bodyLeft) bodyLeft = rects[bIdx].left;
        if (rects[bIdx].right > bodyRight) bodyRight = rects[bIdx].right;
      }
      var bRect = { left: bodyLeft, right: bodyRight, width: bodyRight - bodyLeft };
      var rowGap = lRect.left - bRect.right;
      if (!worst || rowGap < worst.gap) {
        worst = { tblSvg: null, lblSvg: null, bodyRect: bRect, labelRect: lRect, gap: rowGap };
      }
    }
    return worst;
  }

  function restoreLabeledViewBoxes(svg) {
    var tblSvgs = svg.querySelectorAll('svg[data-table="true"]');
    for (var i = 0; i < tblSvgs.length; i++) {
      if (tblSvgs[i].dataset.origViewBox) {
        tblSvgs[i].setAttribute("viewBox", tblSvgs[i].dataset.origViewBox);
      }
    }
  }

  function nudgeLabeledTableLeft(tblSvg, outerRect, shiftPx) {
    if (!tblSvg || shiftPx <= 0 || outerRect.height <= 0) return false;
    var vbAttr = tblSvg.getAttribute("viewBox");
    if (!vbAttr) return false;
    var parts = vbAttr.trim().split(/[\s,]+/).map(Number);
    if (parts.length !== 4 || parts.some(function (v) { return !Number.isFinite(v); }) || parts[3] <= 0) {
      return false;
    }
    if (!tblSvg.dataset.origViewBox) tblSvg.dataset.origViewBox = vbAttr;
    var unitsPerPx = parts[3] / outerRect.height;
    parts[0] = +(parts[0] + shiftPx * unitsPerPx).toFixed(2);
    tblSvg.setAttribute("viewBox", parts.join(" "));
    return true;
  }

  function getZoomScaleForEl(el) {
    if (!el || typeof el.closest !== "function") return 1;
    if (!document.documentElement.dataset.contentZoom) return 1;
    if (!el.closest(".main")) return 1;
    var pct = parseInt(document.documentElement.dataset.contentZoom, 10);
    return (pct >= ZOOM_MIN && pct <= ZOOM_MAX) ? (pct / 100) : 1;
  }

  function fitWideDisplayMath() {
    if (mathFitPrinting) return 0;
    var containers = Array.prototype.slice.call(document.querySelectorAll('mjx-container[display="true"]'));
    if (!containers.length) return 0;

    var items = [];
    for (var i = 0; i < containers.length; i++) {
      var c = containers[i];
      var svg = c.querySelector(":scope > svg");
      if (!svg) continue;
      var anchor = c.closest(".equation-anchor");
      if (anchor) delete anchor.dataset.stackedTag;
      c.style.removeProperty("font-size");
      svg.style.removeProperty("width");
      restoreLabeledViewBoxes(svg);
      c.classList.remove("math-scrollable", "math-scrolled-end");
      items.push({ c: c, svg: svg, z: getZoomScaleForEl(c) });
    }
    if (!items.length) return 0;

    var plans = [];
    var labeledItems = [];
    for (var j = 0; j < items.length; j++) {
      var item = items[j];
      var z = item.z || 1;
      var cs = getComputedStyle(item.c);
      var padX = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
      var availW = item.c.clientWidth - padX;
      if (availW <= 40) continue;
      var labeled = measureLabeledEquation(item.svg);
      if (labeled) {
        var outerR = item.svg.getBoundingClientRect();
        var outerW = outerR.width / z;
        var bodyW = labeled.bodyRect.width / z;
        var labelW = labeled.labelRect.width / z;
        var gapPx = labeled.gap / z;
        var effW = Math.min(availW, outerW || availW);
        var leftGap0 = (labeled.bodyRect.left - outerR.left) / z;
        if (
          gapPx < MATH_FIT_TARGET_TAG_GAP_PX ||
          leftGap0 < -0.5 ||
          bodyW > effW ||
          outerW > availW + 1 ||
          item.c.scrollWidth > item.c.clientWidth + 2
        ) {
          var neededW = Math.max(
            outerW,
            item.c.scrollWidth - padX,
            bodyW + 2 * (labelW + MATH_FIT_TARGET_TAG_GAP_PX)
          );
          var rawScale = (availW - 6) / Math.max(neededW, 1);
          var scale = Math.max(MATH_FIT_MIN_SCALE, Math.min(1, rawScale));
          plans.push({ c: item.c, svg: item.svg, scale: scale, availW: availW, isLabeled: true });
          labeledItems.push({ c: item.c, svg: item.svg, scale: scale, availW: availW, z: z });
        }
        continue;
      }
      var naturalW = item.svg.getBoundingClientRect().width / z;
      for (var ch = 0; ch < item.svg.children.length; ch++) {
        var cw = item.svg.children[ch].getBoundingClientRect().width / z;
        if (cw > naturalW) naturalW = cw;
      }
      if (naturalW > availW + 1) {
        var plainScale = Math.max(MATH_FIT_MIN_SCALE, Math.min(1, (availW - 4) / naturalW));
        plans.push({ c: item.c, svg: item.svg, scale: plainScale, availW: availW, isLabeled: false });
      }
    }

    for (var p = 0; p < plans.length; p++) {
      plans[p].c.style.setProperty("font-size", (plans[p].scale * 100).toFixed(2) + "%", "important");
    }

    for (var l = 0; l < labeledItems.length; l++) {
      var lItem = labeledItems[l];
      var lz = lItem.z || 1;
      var lScale = lItem.scale;
      for (var pass = 0; pass < 2; pass++) {
        var afterOuter = lItem.svg.getBoundingClientRect();
        var after = measureLabeledEquation(lItem.svg);
        if (!after) break;
        var afterOuterW = afterOuter.width / lz;
        var afterBodyW = after.bodyRect.width / lz;
        var afterLabelW = after.labelRect.width / lz;
        var afterGap = after.gap / lz;
        var afterLeft = (after.bodyRect.left - afterOuter.left) / lz;
        var afterOverflow = afterOuterW > lItem.availW + 1 || lItem.c.scrollWidth > lItem.c.clientWidth + 2;
        if (afterGap >= MATH_FIT_MIN_TAG_GAP_PX && afterLeft >= -0.5 && !afterOverflow) break;
        if (lScale > MATH_FIT_MIN_SCALE) {
          var denom = Math.max(
            afterOuterW,
            afterBodyW + 2 * afterLabelW,
            1
          );
          var targetSpan = afterOverflow ? (lItem.availW - 6) : (lItem.availW - 2 * MATH_FIT_TARGET_TAG_GAP_PX);
          var ratio = targetSpan / denom;
          var nextScale = Math.max(MATH_FIT_MIN_SCALE, Math.min(lScale - 0.01, lScale * ratio));
          if (nextScale < lScale - 0.001) {
            lScale = nextScale;
            lItem.c.style.setProperty("font-size", (lScale * 100).toFixed(2) + "%", "important");
            continue;
          }
        }
        break;
      }
      var floorOuter = lItem.svg.getBoundingClientRect();
      var floorPair = measureLabeledEquation(lItem.svg);
      if (floorPair && (floorPair.gap / lz) < MATH_FIT_MIN_TAG_GAP_PX) {
        var floorOuterW = floorOuter.width / lz;
        var floorBodyW = floorPair.bodyRect.width / lz;
        var floorLabelW = floorPair.labelRect.width / lz;
        var leftSlack = (floorPair.bodyRect.left - floorOuter.left) / lz;
        var asymNeeded = floorBodyW + floorLabelW + MATH_FIT_TARGET_TAG_GAP_PX + 8;
        if (floorPair.tblSvg && leftSlack > 6 && asymNeeded <= floorOuterW + 1) {
          var shiftPx = Math.min(MATH_FIT_TARGET_TAG_GAP_PX - (floorPair.gap / lz), leftSlack - 6);
          if (shiftPx > 0.5) nudgeLabeledTableLeft(floorPair.tblSvg, floorOuter, shiftPx * lz);
        } else {
          var minSvgW = Math.ceil(floorBodyW + 2 * (floorLabelW + MATH_FIT_TARGET_TAG_GAP_PX));
          if (minSvgW > floorOuterW + 1) {
            lItem.svg.style.width = minSvgW + "px";
          }
        }
      }
    }

    for (var s = 0; s < items.length; s++) {
      var eqC = items[s].c;
      var eqSvg = items[s].svg;
      var sz = items[s].z || 1;
      var eqAnchor = eqC.closest(".equation-anchor");
      var pair = eqAnchor && measureLabeledEquation(eqSvg);
      if (!pair || !pair.tblSvg || !/^eq-[0-9]+[a-z]?-[0-9]+[a-z]?$/.test(eqAnchor.id)) continue;
      var width = eqC.clientWidth;
      if (width < 48 || eqC.scrollWidth <= width + 2 || (pair.bodyRect.width / sz) > width - 14) continue;
      var oldWidth = eqSvg.style.width;
      var oldBox = pair.tblSvg.getAttribute("viewBox");
      restoreLabeledViewBoxes(eqSvg);
      eqAnchor.dataset.stackedTag = "(" + eqAnchor.id.slice(3) + ")";
      eqSvg.style.width = (width - 6) + "px";
      var box = pair.tblSvg.getBoundingClientRect();
      var bounds = eqC.getBoundingClientRect();
      if (box.left < bounds.left || box.right > bounds.right) {
        delete eqAnchor.dataset.stackedTag;
        eqSvg.style.width = oldWidth;
        if (oldBox) pair.tblSvg.setAttribute("viewBox", oldBox);
      }
    }

    for (var k = 0; k < items.length; k++) {
      var cont = items[k].c;
      if (cont.scrollWidth > cont.clientWidth + 2) {
        cont.classList.add("math-scrollable");
        if (!cont.hasAttribute("tabindex")) cont.setAttribute("tabindex", "0");
        if (!cont.dataset.mathScrollBound) {
          cont.dataset.mathScrollBound = "1";
          (function (el) {
            el.addEventListener("scroll", function () { syncMathScrollHint(el); }, { passive: true });
          })(cont);
        }
        syncMathScrollHint(cont);
      }
    }
    return plans.length;
  }

  function scheduleFitWideDisplayMath() {
    if (mathFitScheduled || mathFitPrinting) return;
    mathFitScheduled = true;
    requestAnimationFrame(function () {
      mathFitScheduled = false;
      if (!mathFitPrinting) fitWideDisplayMath();
    });
  }

  function runFitWideDisplayMath() {
    try { fitWideDisplayMath(); } catch (_e) {}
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
        } else {
          scheduleFitWideDisplayMath();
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
      if ((document.documentElement.classList.contains("beginner-mode") ||
           document.documentElement.dataset.readingDepth === "beginner") &&
          cur.matches && cur.matches("details.details-proof, details.details-reading, details.details-script, [data-level='advanced'], [data-tier='L3']")) {
        cur.classList.add("beginner-force-show");
        changed = true;
      }
      if (cur.classList && cur.classList.contains("is-delta-hidden-basic")) {
        cur.classList.add("is-delta-user-open");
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
      var offset = (topbar ? topbar.offsetHeight : 54) + 28;
      var y = el.getBoundingClientRect().top + window.scrollY - offset;
      window.scrollTo({ top: Math.max(0, y), left: 0, behavior: "smooth" });
    });
    return true;
  }

  function getCanonicalCrossLangHash() {
    var raw = window.location.hash || "";
    if (!raw || raw.length <= 1) return "";
    var decoded = raw;
    try { decoded = "#" + decodeURIComponent(raw.slice(1)); } catch (_e) {}
    return CANONICAL_CROSS_LANG_HASH_RE.test(decoded) ? ("#" + encodeURIComponent(decoded.slice(1))) : "";
  }

  function syncCrossLangLinks() {
    var safeHash = getCanonicalCrossLangHash();
    var links = document.querySelectorAll(
      ".lang-pill a[hreflang], a.course-lang[hreflang], a.topnav-lang[hreflang], a.topnav-lang, a.course-lang"
    );
    for (var i = 0; i < links.length; i++) {
      var link = links[i];
      var base = link.dataset.baseHref || (link.getAttribute("href") || "").split("#")[0];
      if (!base || base.charAt(0) === "#" || !isSafeHref(base)) continue;
      link.dataset.baseHref = base;
      link.setAttribute("href", safeHash ? (base + safeHash) : base);
    }
  }

  function bindPrintAndMathFit() {
    window.addEventListener("resize", scheduleFitWideDisplayMath);
    if (document.fonts && typeof document.fonts.addEventListener === "function") {
      document.fonts.addEventListener("loadingdone", scheduleFitWideDisplayMath);
    }
    window.addEventListener("beforeprint", function () {
      mathFitPrinting = true;
      document.querySelectorAll('mjx-container[display="true"]').forEach(function (c) {
        c.style.removeProperty("font-size");
        var anchor = c.closest(".equation-anchor");
        if (anchor) delete anchor.dataset.stackedTag;
        var svg = c.querySelector(":scope > svg");
        if (svg) {
          svg.style.removeProperty("width");
          restoreLabeledViewBoxes(svg);
        }
        c.classList.remove("math-scrollable", "math-scrolled-end");
      });
      if (document.documentElement.dataset.tutorialPrintLayout !== "a4") {
        document.querySelectorAll("details:not(.sidebar-drawer):not(.topnav-dropdown)").forEach(function (d) {
          if (!d.open) {
            d.dataset.omniPrintOpened = "1";
            d.open = true;
          }
        });
      }
    });
    window.addEventListener("afterprint", function () {
      mathFitPrinting = false;
      if (document.documentElement.dataset.tutorialPrintLayout !== "a4") {
        document.querySelectorAll('details[data-omni-print-opened="1"]').forEach(function (d) {
          d.open = false;
          delete d.dataset.omniPrintOpened;
        });
      }
      scheduleFitWideDisplayMath();
    });
  }

  function bindAnchorNavigation() {
    var handleHash = function () {
      syncCrossLangLinks();
      var target = getHashTarget(window.location.hash);
      if (target) ensureArchiveOpenForTarget(target);
    };
    handleHash();
    window.addEventListener("hashchange", handleHash);
    document.addEventListener("click", function (e) {
      var langLink = e.target && e.target.closest
        ? e.target.closest(".lang-pill a[hreflang], a.course-lang[hreflang], a.topnav-lang[hreflang], a.topnav-lang, a.course-lang")
        : null;
      if (langLink) {
        syncCrossLangLinks();
        return;
      }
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

  /* ---------------- 8. <OmniAcousticDeck> 2.0 Unified Acoustic Stethoscope ---------------- */

  var audioPeaksMap = null;
  var activeAwp = null;
  var awpRafId = 0;
  var awpPlayIntentSeq = 0;
  var awpInstances = [];
  var sharedAudioCtx = null;
  var audioGainMap = typeof WeakMap !== "undefined" ? new WeakMap() : null;
  var crossfadingAudio = typeof WeakSet !== "undefined" ? new WeakSet() : null;
  var CROSSFADE_SEC = 0.015; // 15 ms click-free smooth crossfade

  function normalizeAudioKey(src) {
    if (!src) return "";
    var clean = String(src).split(/[?#]/)[0].replace(/\\/g, "/");
    var m = clean.match(/((?:codes|assets)\/.+\.(?:wav|ogg))$/i);
    if (m) return m[1];
    return clean.replace(/^(?:\.\.\/)+/, "").replace(/^\/+/, "");
  }

  var audioMessageBridgeBound = false;

  function broadcastIframeAudioPause(exceptWindow, reason) {
    var frames = document.querySelectorAll(".sim-embed-iframe");
    for (var i = 0; i < frames.length; i++) {
      var cw = frames[i].contentWindow;
      if (!cw || cw === exceptWindow) continue;
      try {
        cw.postMessage({ type: "omni-audio-pause", reason: reason || "host-audio" }, "*");
      } catch (_e) {}
    }
  }

  function initAudioMessageBridge() {
    if (audioMessageBridgeBound) return;
    audioMessageBridgeBound = true;
    window.addEventListener("message", function (e) {
      if (!e || !e.data || typeof e.data !== "object") return;
      if (e.data.type !== "omni-audio-claim") return;
      pauseAllAudioExcept(null, false);
      document.querySelectorAll("audio").forEach(function (a) {
        if (!a.paused) {
          try { a.pause(); } catch (_err) {}
        }
      });
      broadcastIframeAudioPause(e.source || null, "other-frame");
    });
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

  function getSharedAudioCtx() {
    if (window.location.protocol === "file:") return null;
    if (sharedAudioCtx) return sharedAudioCtx;
    var Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    try {
      sharedAudioCtx = new Ctx();
      return sharedAudioCtx;
    } catch (_e) {
      return null;
    }
  }

  function ensureGainNodeForAudio(audioEl) {
    if (!audioEl || !audioGainMap) return null;
    if (audioGainMap.has(audioEl)) return audioGainMap.get(audioEl);
    var ctx = getSharedAudioCtx();
    if (!ctx) return null;
    try {
      var src = ctx.createMediaElementSource(audioEl);
      var gainNode = ctx.createGain();
      gainNode.gain.value = 1;
      src.connect(gainNode);
      gainNode.connect(ctx.destination);
      var entry = { ctx: ctx, src: src, node: gainNode, gain: gainNode.gain };
      audioGainMap.set(audioEl, entry);
      return entry;
    } catch (_e) {
      audioGainMap.set(audioEl, null);
      return null;
    }
  }

  function decodeDynamicPeaksIfNeeded(inst) {
    if (!inst || inst.peaksHydrated || inst.dynamicDecoding) return;
    if (window.location.protocol === "file:" || typeof fetch !== "function") return;
    var src = inst.audio && (inst.audio.currentSrc || inst.audio.getAttribute("src"));
    if (!src) return;
    var ctx = getSharedAudioCtx();
    if (!ctx || typeof ctx.decodeAudioData !== "function") return;
    inst.dynamicDecoding = true;
    fetch(src)
      .then(function (r) { return r.ok ? r.arrayBuffer() : null; })
      .then(function (buf) { return buf ? ctx.decodeAudioData(buf) : null; })
      .then(function (audioBuf) {
        if (!audioBuf || !audioBuf.length) return;
        var ch = audioBuf.getChannelData(0);
        var bins = 160;
        var step = Math.max(1, Math.floor(ch.length / bins));
        var peaks = [];
        var maxPeak = 1e-6;
        for (var b = 0; b < bins; b++) {
          var start = b * step;
          var end = Math.min(ch.length, start + step);
          var pk = 0;
          for (var j = start; j < end; j++) {
            var v = Math.abs(ch[j]);
            if (v > pk) pk = v;
          }
          if (pk > maxPeak) maxPeak = pk;
          peaks.push(pk);
        }
        inst.peaks = peaks.map(function (v) { return Math.round((v / maxPeak) * 100); });
        inst.peaksHydrated = true;
        if (!inst.metaDur && audioBuf.duration > 0) inst.metaDur = audioBuf.duration;
        syncPlayhead(inst);
      })
      .catch(function () {});
  }

  function pauseAllAudioExcept(exceptInst, keepCrossfading) {
    for (var i = 0; i < awpInstances.length; i++) {
      var inst = awpInstances[i];
      if (inst === exceptInst) continue;
      if (keepCrossfading && crossfadingAudio && crossfadingAudio.has(inst.audio)) continue;
      if (inst.audio && !inst.audio.paused) {
        try { inst.audio.pause(); } catch (_e) {}
      }
      setInstancePlayingVisual(inst, false);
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
        (IS_EN ? "Click wave to seek · ±0.5s · A-B loop" : "点击波形跳播 · ±0.5s 微调 · A-B 循环");
    }
    return IS_EN ? "Click wave to seek · ±0.5s · A-B loop" : "点击波形任意位置跳播 · ±0.5s 微调 · A-B 循环";
  }

  function setInstancePlayingVisual(inst, playing) {
    if (!inst) return;
    if (inst.root) inst.root.classList.toggle("is-playing", playing);
    if (inst.playBtn) {
      inst.playBtn.textContent = playing ? "❚❚" : "▶";
      inst.playBtn.setAttribute("aria-label", IS_EN ? (playing ? "Pause audio" : "Play audio") : (playing ? "暂停音频" : "播放音频"));
    }
    if (inst.tdTrigger) {
      inst.tdTrigger.classList.toggle("is-playing", playing);
      if (inst.tdPlayBtn) {
        inst.tdPlayBtn.textContent = playing ? "❚❚" : "▶";
        inst.tdPlayBtn.setAttribute("aria-label", IS_EN ? (playing ? "Pause audio" : "Play audio") : (playing ? "暂停音频" : "播放音频"));
      }
    }
    if (inst.dockRef) {
      inst.dockRef.syncVisuals();
    }
  }

  function updateLoopButtonUI(inst) {
    if (!inst || !inst.loopBtn) return;
    inst.loopBtn.classList.remove("is-armed", "is-active");
    if (inst.loopEnabled && inst.loopA !== null && inst.loopB !== null) {
      inst.loopBtn.classList.add("is-active");
      inst.loopBtn.setAttribute("aria-pressed", "true");
      inst.loopBtn.textContent = "A-B " + inst.loopA.toFixed(1) + "–" + inst.loopB.toFixed(1) + "s";
    } else if (inst.loopA !== null) {
      inst.loopBtn.classList.add("is-armed");
      inst.loopBtn.setAttribute("aria-pressed", "true");
      inst.loopBtn.textContent = IS_EN
        ? ("A:" + inst.loopA.toFixed(1) + "s → Set B")
        : ("A:" + inst.loopA.toFixed(1) + "s → 设B");
    } else {
      inst.loopBtn.setAttribute("aria-pressed", "false");
      inst.loopBtn.textContent = IS_EN ? "A-B Loop" : "A-B 循环";
    }
  }

  function cycleABLoop(inst) {
    if (!inst) return;
    var cur = inst.audio ? (inst.audio.currentTime || 0) : 0;
    var dur = getInstDur(inst);
    if (inst.loopEnabled) {
      inst.loopA = null;
      inst.loopB = null;
      inst.loopEnabled = false;
    } else if (inst.loopA === null) {
      inst.loopA = Math.max(0, Math.min(dur, cur));
      inst.loopB = null;
      inst.loopEnabled = false;
    } else {
      var a = inst.loopA;
      var b = cur;
      if (Math.abs(b - a) < 0.08) {
        b = Math.min(dur, a + Math.max(0.5, dur * 0.25));
      }
      inst.loopA = Math.min(a, b);
      inst.loopB = Math.max(a, b);
      if (inst.loopB - inst.loopA < 0.05) {
        inst.loopA = 0;
        inst.loopB = dur;
      }
      inst.loopEnabled = true;
      seekAndPlay(inst, inst.loopA, true);
    }
    updateLoopButtonUI(inst);
    syncPlayhead(inst);
  }

  function drawWaveform(inst, progressRatio) {
    var canvas = inst.canvas;
    var stage = inst.stage;
    if (!canvas || !stage) return;
    var rect = stage.getBoundingClientRect();
    var w = Math.max(120, Math.floor(rect.width || 360));
    var h = Math.max(36, Math.floor(rect.height || 60));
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
    var isDark = document.documentElement.dataset.theme === "dark";
    var playedCol = (cs.getPropertyValue("--cobalt") || "#1C4A86").trim();
    var restCol = isDark ? "#3B4757" : "#C9C2B3";
    var midCol = isDark ? "#26303D" : "#E6E1D5";
    var tealCol = (cs.getPropertyValue("--teal") || "#0C6B64").trim();

    // Draw A-B loop region shading & pins if armed/active
    var dur = getInstDur(inst);
    if (dur > 0 && inst.loopA !== null) {
      var xA = Math.max(0, Math.min(1, inst.loopA / dur)) * w;
      if (inst.loopEnabled && inst.loopB !== null) {
        var xB = Math.max(0, Math.min(1, inst.loopB / dur)) * w;
        ctx.fillStyle = isDark ? "rgba(73, 184, 174, 0.22)" : "rgba(12, 107, 100, 0.14)";
        ctx.fillRect(xA, 0, Math.max(2, xB - xA), h);
        ctx.fillStyle = tealCol;
        ctx.fillRect(xB - 1, 0, 2, h);
      }
      ctx.fillStyle = tealCol;
      ctx.fillRect(xA, 0, 2, h);
    }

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
    if (!inst) return;
    var known = hasKnownDur(inst);
    var dur = known ? getInstDur(inst) : 0;
    var rawCur = forcedTime !== undefined && forcedTime !== null
      ? Number(forcedTime) || 0
      : ((inst.audio && inst.audio.currentTime) || 0);
    var cur = known ? Math.max(0, Math.min(dur, rawCur)) : Math.max(0, rawCur);
    var ratio = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;
    if (inst.playhead) inst.playhead.style.left = (ratio * 100).toFixed(3) + "%";
    if (inst.timeEl) inst.timeEl.textContent = fmtSec(cur) + " / " + (known ? fmtSec(dur) : "--");
    if (inst.stage) {
      inst.stage.setAttribute("aria-valuemax", known ? dur.toFixed(2) : "0");
      inst.stage.setAttribute("aria-valuenow", cur.toFixed(2));
    }
    if (inst.tdDurEl && known) {
      inst.tdDurEl.textContent = fmtSec(dur);
    }
    drawWaveform(inst, ratio);
  }

  function awpTickRaf() {
    if (!activeAwp || !activeAwp.audio || !activeAwp.audio.isConnected ||
        activeAwp.audio.paused || activeAwp.audio.ended) {
      stopAwpRaf();
      return;
    }
    if (activeAwp.loopEnabled && activeAwp.loopA !== null && activeAwp.loopB !== null) {
      if (activeAwp.audio.currentTime >= activeAwp.loopB - 0.012) {
        try { activeAwp.audio.currentTime = activeAwp.loopA; } catch (_e) {}
      }
    }
    syncPlayhead(activeAwp);
    awpRafId = requestAnimationFrame(awpTickRaf);
  }

  function seekAndPlay(inst, targetSec, shouldPlay) {
    if (!inst || !inst.audio) return;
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
        pauseAllAudioExcept(inst, false);
        var gn = ensureGainNodeForAudio(inst.audio);
        if (gn && gn.gain && typeof gn.gain.cancelScheduledValues === "function") {
          try {
            if (gn.ctx.state === "suspended") gn.ctx.resume().catch(function () {});
            gn.gain.cancelScheduledValues(gn.ctx.currentTime);
            gn.gain.setValueAtTime(1, gn.ctx.currentTime);
          } catch (_e) {}
        } else {
          inst.audio.volume = 1;
        }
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

  /* 15 ms Click-Free Smooth Crossfade Hot-Switch between two instances at exact same timestamp */
  function crossfadeSwitch(fromInst, toInst) {
    if (!toInst || !toInst.audio) return;
    if (fromInst === toInst) {
      if (toInst.audio.paused) {
        seekAndPlay(toInst, toInst.audio.currentTime || 0, true);
      }
      return;
    }

    var wasPlaying = Boolean(fromInst && fromInst.audio && !fromInst.audio.paused);
    var syncTime = fromInst && fromInst.audio ? (fromInst.audio.currentTime || 0) : 0;
    var rate = fromInst && fromInst.audio ? (fromInst.audio.playbackRate || 1) : 1;

    // Transfer playback rate & A-B loop bounds seamlessly
    toInst.audio.playbackRate = rate;
    toInst.audio.defaultPlaybackRate = rate;
    if (fromInst) {
      toInst.loopA = fromInst.loopA;
      toInst.loopB = fromInst.loopB;
      toInst.loopEnabled = fromInst.loopEnabled;
      updateLoopButtonUI(toInst);
    }
    if (toInst.root) {
      toInst.root.querySelectorAll(".awp-rate-btn").forEach(function (b) {
        var match = Math.abs(Number(b.dataset.rate) - rate) < 0.01;
        b.classList.toggle("active", match);
        b.setAttribute("aria-pressed", String(match));
      });
    }

    if (!wasPlaying) {
      seekAndPlay(toInst, syncTime, true);
      return;
    }

    var mySeq = ++awpPlayIntentSeq;
    var fromAudio = fromInst.audio;
    var toAudio = toInst.audio;

    var startFade = function () {
      if (mySeq !== awpPlayIntentSeq) return;
      var liveTime = (fromAudio && !fromAudio.paused && Number.isFinite(fromAudio.currentTime))
        ? fromAudio.currentTime
        : syncTime;
      var realToDur = getInstDur(toInst);
      var liveTargetT = Math.max(0, Math.min(Math.max(0, realToDur - 0.03), liveTime));
      if (crossfadingAudio) {
        crossfadingAudio.add(fromAudio);
        crossfadingAudio.add(toAudio);
      }
      try { toAudio.currentTime = liveTargetT; } catch (_e) {}

      var fromGn = ensureGainNodeForAudio(fromAudio);
      var toGn = ensureGainNodeForAudio(toAudio);

      if (fromGn && toGn && fromGn.ctx === toGn.ctx && fromGn.gain && toGn.gain && typeof toGn.gain.linearRampToValueAtTime === "function") {
        var ctx = toGn.ctx;
        if (ctx.state === "suspended") ctx.resume().catch(function () {});
        var now = ctx.currentTime;
        fromGn.gain.cancelScheduledValues(now);
        toGn.gain.cancelScheduledValues(now);
        fromGn.gain.setValueAtTime(Math.max(0.0001, fromGn.gain.value || 1), now);
        fromGn.gain.linearRampToValueAtTime(0.0001, now + CROSSFADE_SEC);
        toGn.gain.setValueAtTime(0.0001, now);
        toGn.gain.linearRampToValueAtTime(1.0, now + CROSSFADE_SEC);
        var p = toAudio.play();
        if (p && typeof p.catch === "function") p.catch(function () {});
        setTimeout(function () {
          try { fromAudio.pause(); } catch (_e) {}
          try {
            fromGn.gain.cancelScheduledValues(ctx.currentTime);
            fromGn.gain.setValueAtTime(1.0, ctx.currentTime);
          } catch (_e) {}
          if (crossfadingAudio) {
            crossfadingAudio.delete(fromAudio);
            crossfadingAudio.delete(toAudio);
          }
          setInstancePlayingVisual(fromInst, false);
        }, Math.ceil(CROSSFADE_SEC * 1000) + 8);
      } else {
        // Fallback smooth volume crossfade (e.g. file:// or restricted AudioContext)
        toAudio.volume = 0.05;
        var pf = toAudio.play();
        if (pf && typeof pf.catch === "function") pf.catch(function () {});
        setTimeout(function () {
          try { fromAudio.volume = 0.45; toAudio.volume = 0.55; } catch (_e) {}
        }, 5);
        setTimeout(function () {
          try { fromAudio.volume = 0.05; toAudio.volume = 1.0; } catch (_e) {}
        }, 11);
        setTimeout(function () {
          try { fromAudio.pause(); fromAudio.volume = 1.0; } catch (_e) {}
          if (crossfadingAudio) {
            crossfadingAudio.delete(fromAudio);
            crossfadingAudio.delete(toAudio);
          }
          setInstancePlayingVisual(fromInst, false);
        }, 18);
      }
      activeAwp = toInst;
      setInstancePlayingVisual(toInst, true);
      syncPlayhead(toInst, liveTargetT);
    };

    if (toAudio.readyState === 0) {
      toAudio.addEventListener("loadedmetadata", startFade, { once: true });
      try { toAudio.load(); } catch (_e) {}
    } else {
      startFade();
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

  function buildDeckShell(label, metaDur, metaText) {
    var wrap = document.createElement("div");
    wrap.className = "audio-wave-player omni-acoustic-deck";
    wrap.dataset.component = "OmniAcousticDeck";
    wrap.innerHTML =
      '<div class="awp-header">' +
        '<div class="awp-left">' +
          '<button type="button" class="awp-play-btn" aria-label="' + escHtml(IS_EN ? "Play audio" : "播放音频") + '">▶</button>' +
          '<span class="awp-title" title="' + escHtml(label) + '">' + escHtml(label) + "</span>" +
        "</div>" +
        '<div class="awp-controls">' +
          '<span class="awp-time">0.00s / ' + escHtml(metaDur > 0 ? fmtSec(metaDur) : "--") + "</span>" +
          '<span class="awp-nudge-group" role="group" aria-label="' + escHtml(IS_EN ? "Step seek" : "微调跳播") + '">' +
            '<button type="button" class="oad-ctrl-btn" data-nudge="-0.5" title="' + escHtml(IS_EN ? "Back 0.5s" : "快退 0.5 秒") + '">−0.5s</button>' +
            '<button type="button" class="oad-ctrl-btn" data-nudge="0.5" title="' + escHtml(IS_EN ? "Forward 0.5s" : "快进 0.5 秒") + '">+0.5s</button>' +
          "</span>" +
          '<button type="button" class="oad-ctrl-btn oad-loop-btn" data-ab-loop aria-pressed="false" title="' + escHtml(IS_EN ? "Click to set A, click again to set B loop, third click clears" : "第 1 次设起点 A，第 2 次设终点 B 循环，第 3 次清除") + '">' + escHtml(IS_EN ? "A-B Loop" : "A-B 循环") + "</button>" +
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
    return wrap;
  }

  function bindDeckControls(wrap, getActiveInst) {
    var playBtn = wrap.querySelector(".awp-play-btn");
    var stage = wrap.querySelector(".awp-wave-stage");
    var hoverLine = wrap.querySelector(".awp-hover-line");
    var hoverTip = wrap.querySelector(".awp-hover-tip");
    var loopBtn = wrap.querySelector("[data-ab-loop]");

    playBtn.addEventListener("click", function () {
      var inst = getActiveInst();
      if (!inst || !inst.audio) return;
      ++awpPlayIntentSeq;
      if (inst.audio.paused) {
        decodeDynamicPeaksIfNeeded(inst);
        pauseAllAudioExcept(inst, false);
        var gn = ensureGainNodeForAudio(inst.audio);
        if (gn && gn.gain && typeof gn.gain.cancelScheduledValues === "function") {
          try {
            if (gn.ctx.state === "suspended") gn.ctx.resume().catch(function () {});
            gn.gain.cancelScheduledValues(gn.ctx.currentTime);
            gn.gain.setValueAtTime(1, gn.ctx.currentTime);
          } catch (_e) {}
        } else {
          inst.audio.volume = 1;
        }
        var p = inst.audio.play();
        if (p && typeof p.catch === "function") p.catch(function () {});
      } else {
        inst.audio.pause();
      }
    });

    wrap.querySelectorAll("[data-nudge]").forEach(function (nb) {
      nb.addEventListener("click", function () {
        var inst = getActiveInst();
        if (!inst || !inst.audio) return;
        var delta = Number(nb.dataset.nudge) || 0;
        var cur = inst.audio._pendingSeek ? inst.audio._pendingSeek.target : (inst.audio.currentTime || 0);
        seekAndPlay(inst, cur + delta, !inst.audio.paused);
      });
    });

    if (loopBtn) {
      loopBtn.addEventListener("click", function () {
        cycleABLoop(getActiveInst());
      });
    }

    wrap.querySelectorAll(".awp-rate-btn").forEach(function (rb) {
      rb.addEventListener("click", function () {
        var inst = getActiveInst();
        if (!inst || !inst.audio) return;
        var r = Number(rb.dataset.rate) || 1;
        inst.audio.playbackRate = r;
        inst.audio.defaultPlaybackRate = r;
        wrap.querySelectorAll(".awp-rate-btn").forEach(function (b) {
          var match = b === rb;
          b.classList.toggle("active", match);
          b.setAttribute("aria-pressed", String(match));
        });
      });
    });

    var ratioFromClientX = function (clientX) {
      var rect = stage.getBoundingClientRect();
      if (!rect.width) return 0;
      return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    };

    stage.addEventListener("mousemove", function (e) {
      var inst = getActiveInst();
      if (!inst) return;
      var ratio = ratioFromClientX(e.clientX);
      var sec = ratio * getInstDur(inst);
      stage.classList.add("is-hovering");
      hoverLine.style.left = (ratio * 100).toFixed(2) + "%";
      hoverTip.textContent = fmtSec(sec);
      hoverTip.style.left = (ratio * 100).toFixed(2) + "%";
      hoverTip.style.transform = ratio < 0.12 ? "translateX(4px)" : (ratio > 0.88 ? "translateX(calc(-100% - 4px))" : "translateX(-50%)");
    });
    stage.addEventListener("mouseleave", function () {
      stage.classList.remove("is-hovering");
    });
    stage.addEventListener("click", function (e) {
      var inst = getActiveInst();
      if (!inst) return;
      var ratio = ratioFromClientX(e.clientX);
      decodeDynamicPeaksIfNeeded(inst);
      seekAndPlay(inst, ratio * getInstDur(inst), true);
    });
    stage.addEventListener("keydown", function (e) {
      var inst = getActiveInst();
      if (!inst || !inst.audio) return;
      var cur = inst.audio._pendingSeek ? inst.audio._pendingSeek.target : (inst.audio.currentTime || 0);
      var step = e.shiftKey ? 2 : 0.5;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        seekAndPlay(inst, cur - step, !inst.audio.paused);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        seekAndPlay(inst, cur + step, !inst.audio.paused);
      } else if (e.key === "Home") {
        e.preventDefault();
        seekAndPlay(inst, 0, !inst.audio.paused);
      } else if (e.key === "End") {
        e.preventDefault();
        seekAndPlay(inst, getInstDur(inst), false);
      } else if (e.key === " ") {
        e.preventDefault();
        playBtn.click();
      }
    });
  }

  function bindAudioEvents(inst) {
    var audioEl = inst.audio;
    audioEl.addEventListener("play", function () {
      decodeDynamicPeaksIfNeeded(inst);
      pauseAllAudioExcept(inst, true);
      activeAwp = inst;
      setInstancePlayingVisual(inst, true);
      syncPlayhead(inst);
      stopAwpRaf();
      awpRafId = requestAnimationFrame(awpTickRaf);
    });
    audioEl.addEventListener("pause", function () {
      setInstancePlayingVisual(inst, false);
      if (activeAwp === inst) stopAwpRaf();
      syncPlayhead(inst);
    });
    audioEl.addEventListener("ended", function () {
      if (inst.loopEnabled && inst.loopA !== null) {
        seekAndPlay(inst, inst.loopA, true);
        return;
      }
      setInstancePlayingVisual(inst, false);
      if (activeAwp === inst) { stopAwpRaf(); activeAwp = null; }
      syncPlayhead(inst);
    });
    audioEl.addEventListener("timeupdate", function () { syncPlayhead(inst); });
    audioEl.addEventListener("seeked", function () { syncPlayhead(inst); });
    audioEl.addEventListener("loadedmetadata", function () { syncPlayhead(inst); });
  }

  function createAudioRecord(audioEl) {
    var rawSrc = audioEl.getAttribute("src") || (audioEl.querySelector("source") && audioEl.querySelector("source").getAttribute("src")) || "";
    var relKey = normalizeAudioKey(rawSrc);
    var label = audioEl.getAttribute("aria-label") || relKey.split("/").pop() || (IS_EN ? "Audio sample" : "音频样本");
    var rec = audioPeaksMap && audioPeaksMap[relKey] ? audioPeaksMap[relKey] : null;
    var hasRealPeaks = Boolean(rec && Array.isArray(rec.peaks) && rec.peaks.length);
    return {
      relKey: relKey,
      label: label,
      peaks: hasRealPeaks ? rec.peaks : fallbackPeaks(160),
      peaksHydrated: hasRealPeaks,
      metaDur: rec && Number(rec.duration_sec) > 0 ? Number(rec.duration_sec) : 0,
      sr: rec && rec.sample_rate ? rec.sample_rate : 0,
      channels: rec && rec.channels ? rec.channels : 1
    };
  }

  function upgradeStandaloneAudio(audioEl) {
    if (!audioEl || audioEl.dataset.awpReady === "1") return null;
    audioEl.dataset.awpReady = "1";
    var info = createAudioRecord(audioEl);
    var metaText = formatAudioMeta(info.sr, info.channels);
    var wrap = buildDeckShell(info.label, info.metaDur, metaText);
    wrap.dataset.audioKey = info.relKey;

    audioEl.parentNode.insertBefore(wrap, audioEl);
    audioEl.classList.add("awp-native-audio");
    audioEl.removeAttribute("controls");
    wrap.appendChild(audioEl);

    var inst = {
      root: wrap,
      audio: audioEl,
      relKey: info.relKey,
      label: info.label,
      peaks: info.peaks,
      peaksHydrated: info.peaksHydrated,
      metaDur: info.metaDur,
      loopA: null,
      loopB: null,
      loopEnabled: false,
      playBtn: wrap.querySelector(".awp-play-btn"),
      timeEl: wrap.querySelector(".awp-time"),
      titleEl: wrap.querySelector(".awp-title"),
      metaEl: wrap.querySelector(".awp-meta span"),
      stage: wrap.querySelector(".awp-wave-stage"),
      canvas: wrap.querySelector(".awp-canvas"),
      playhead: wrap.querySelector(".awp-playhead"),
      loopBtn: wrap.querySelector("[data-ab-loop]")
    };

    bindDeckControls(wrap, function () { return inst; });
    bindAudioEvents(inst);
    awpInstances.push(inst);
    syncPlayhead(inst, 0);
    return inst;
  }

  function upgradeTableAudioGroup(tableEl, tableAudios) {
    if (!tableEl || !tableAudios.length || tableEl.dataset.oadDockReady === "1") return;
    tableEl.dataset.oadDockReady = "1";

    var hostTarget = tableEl.closest(".table-wrap") || tableEl;
    var dock = document.createElement("div");
    dock.className = "oad-table-dock";
    dock.setAttribute("role", "region");
    dock.setAttribute("aria-label", IS_EN ? "Acoustic comparison stethoscope deck" : "表格音频声学听诊对比台");

    var trackEntries = [];
    var activeIdx = 0;
    var altIdx = tableAudios.length > 1 ? 1 : 0;

    var firstInfo = createAudioRecord(tableAudios[0]);
    var deckWrap = buildDeckShell(firstInfo.label, firstInfo.metaDur, formatAudioMeta(firstInfo.sr, firstInfo.channels));

    var dockTop = document.createElement("div");
    dockTop.className = "oad-dock-top";
    dockTop.innerHTML =
      '<span class="oad-dock-badge">' +
        escHtml(IS_EN ? ("Acoustic Stethoscope · " + tableAudios.length + " Tracks") : ("声学听诊对比台 · 共 " + tableAudios.length + " 轨")) +
      "</span>" +
      (tableAudios.length >= 2
        ? '<button type="button" class="oad-ab-hot-btn" data-hot-switch title="' + escHtml(IS_EN ? "Switch A/B at the exact same timestamp with 15 ms crossfade" : "同时间戳 15 ms 无爆音热切 A/B 盲听") + '">' +
            escHtml(IS_EN ? "⇄ A/B Hot-Switch (15ms)" : "⇄ 同时间戳 A/B 热切 (15ms)") +
          "</button>"
        : "");

    var chipRow = document.createElement("div");
    chipRow.className = "oad-dock-tracks";

    dock.appendChild(dockTop);
    if (tableAudios.length >= 2) dock.appendChild(chipRow);
    dock.appendChild(deckWrap);

    if (hostTarget.parentNode) {
      hostTarget.parentNode.insertBefore(dock, hostTarget.nextSibling);
    }

    var dockApi = {
      selectTrack: function (idx, autoPlayCrossfade) {
        if (idx < 0 || idx >= trackEntries.length) return;
        var prevInst = trackEntries[activeIdx];
        if (idx !== activeIdx) {
          altIdx = activeIdx;
          activeIdx = idx;
        }
        var curInst = trackEntries[activeIdx];
        // Bind shared deck DOM refs to active track
        for (var i = 0; i < trackEntries.length; i++) {
          var t = trackEntries[i];
          var isSel = i === activeIdx;
          t.root = isSel ? deckWrap : null;
          t.playBtn = isSel ? deckWrap.querySelector(".awp-play-btn") : null;
          t.timeEl = isSel ? deckWrap.querySelector(".awp-time") : null;
          t.titleEl = isSel ? deckWrap.querySelector(".awp-title") : null;
          t.metaEl = isSel ? deckWrap.querySelector(".awp-meta span") : null;
          t.stage = isSel ? deckWrap.querySelector(".awp-wave-stage") : null;
          t.canvas = isSel ? deckWrap.querySelector(".awp-canvas") : null;
          t.playhead = isSel ? deckWrap.querySelector(".awp-playhead") : null;
          t.loopBtn = isSel ? deckWrap.querySelector("[data-ab-loop]") : null;
        }
        var titleEl = deckWrap.querySelector(".awp-title");
        if (titleEl) {
          titleEl.textContent = curInst.label;
          titleEl.title = curInst.label;
        }
        var metaEl = deckWrap.querySelector(".awp-meta span");
        if (metaEl) metaEl.textContent = formatAudioMeta(curInst.sr, curInst.channels);
        updateLoopButtonUI(curInst);
        dockApi.syncVisuals();
        syncPlayhead(curInst);

        if (autoPlayCrossfade) {
          if (prevInst && prevInst !== curInst && prevInst.audio && !prevInst.audio.paused) {
            crossfadeSwitch(prevInst, curInst);
          } else if (curInst.audio.paused) {
            seekAndPlay(curInst, curInst.audio.currentTime || 0, true);
          } else {
            curInst.audio.pause();
          }
        }
      },
      syncVisuals: function () {
        var anyPlaying = false;
        for (var i = 0; i < trackEntries.length; i++) {
          var t = trackEntries[i];
          var isCur = i === activeIdx;
          var isAlt = i === altIdx && trackEntries.length >= 2;
          var isPl = Boolean(t.audio && !t.audio.paused);
          if (isPl) anyPlaying = true;
          if (t.tdTrigger) {
            t.tdTrigger.classList.toggle("is-active-track", isCur);
            t.tdTrigger.classList.toggle("is-playing", isPl);
          }
          if (t.tdPlayBtn) {
            t.tdPlayBtn.textContent = isPl ? "❚❚" : "▶";
          }
          if (t.trEl) t.trEl.classList.toggle("oad-row-active", isCur);
          if (t.chipBtn) {
            t.chipBtn.classList.toggle("is-active", isCur);
            t.chipBtn.classList.toggle("is-playing", isPl);
            t.chipBtn.classList.toggle("is-slot-b", isAlt && !isCur);
            t.chipBtn.setAttribute("aria-pressed", String(isCur));
          }
        }
        dock.classList.toggle("is-playing", anyPlaying);
        deckWrap.classList.toggle("is-playing", anyPlaying);
        var playBtn = deckWrap.querySelector(".awp-play-btn");
        if (playBtn) {
          playBtn.textContent = anyPlaying ? "❚❚" : "▶";
        }
        var hotBtn = dockTop.querySelector("[data-hot-switch]");
        if (hotBtn && trackEntries.length >= 2) {
          var aLbl = String.fromCharCode(65 + activeIdx);
          var bLbl = String.fromCharCode(65 + altIdx);
          hotBtn.textContent = IS_EN
            ? ("⇄ Hot-Switch " + aLbl + " ⇄ " + bLbl + " (15ms)")
            : ("⇄ 同时间戳热切 " + aLbl + " ⇄ " + bLbl + " (15ms)");
        }
      }
    };

    for (var idx = 0; idx < tableAudios.length; idx++) {
      (function (i, audioEl) {
        audioEl.dataset.awpReady = "1";
        var info = createAudioRecord(audioEl);
        var shortName = info.label.replace(/\.(?:wav|ogg)$/i, "");
        var tagChar = String.fromCharCode(65 + (i % 26));
        var tr = audioEl.closest("tr");

        // Compact zero-overflow inline trigger inside <td>
        var trig = document.createElement("span");
        trig.className = "oad-td-trigger";
        trig.innerHTML =
          '<button type="button" class="oad-td-play" aria-label="' + escHtml((IS_EN ? "Play " : "播放 ") + info.label) + '">▶</button>' +
          '<span class="oad-td-dur">' + escHtml(info.metaDur > 0 ? fmtSec(info.metaDur) : "--") + "</span>" +
          '<button type="button" class="oad-td-inspect" title="' + escHtml(IS_EN ? "Open in stethoscope deck below" : "在下方声学听诊台查看波形") + '">' +
            escHtml(IS_EN ? ("Deck " + tagChar) : ("听诊 " + tagChar)) +
          "</button>";

        audioEl.parentNode.insertBefore(trig, audioEl);
        audioEl.classList.add("awp-native-audio");
        audioEl.removeAttribute("controls");
        trig.appendChild(audioEl);

        var chip = document.createElement("button");
        chip.type = "button";
        chip.className = "oad-track-chip";
        chip.setAttribute("aria-pressed", String(i === 0));
        chip.textContent = tagChar + ": " + shortName;
        chipRow.appendChild(chip);

        var inst = {
          root: i === 0 ? deckWrap : null,
          audio: audioEl,
          relKey: info.relKey,
          label: info.label,
          peaks: info.peaks,
          peaksHydrated: info.peaksHydrated,
          metaDur: info.metaDur,
          sr: info.sr,
          channels: info.channels,
          loopA: null,
          loopB: null,
          loopEnabled: false,
          tdTrigger: trig,
          tdPlayBtn: trig.querySelector(".oad-td-play"),
          tdDurEl: trig.querySelector(".oad-td-dur"),
          trEl: tr,
          chipBtn: chip,
          dockRef: dockApi,
          playBtn: i === 0 ? deckWrap.querySelector(".awp-play-btn") : null,
          timeEl: i === 0 ? deckWrap.querySelector(".awp-time") : null,
          titleEl: i === 0 ? deckWrap.querySelector(".awp-title") : null,
          metaEl: i === 0 ? deckWrap.querySelector(".awp-meta span") : null,
          stage: i === 0 ? deckWrap.querySelector(".awp-wave-stage") : null,
          canvas: i === 0 ? deckWrap.querySelector(".awp-canvas") : null,
          playhead: i === 0 ? deckWrap.querySelector(".awp-playhead") : null,
          loopBtn: i === 0 ? deckWrap.querySelector("[data-ab-loop]") : null
        };

        inst.tdPlayBtn.addEventListener("click", function () {
          dockApi.selectTrack(i, true);
        });
        trig.querySelector(".oad-td-inspect").addEventListener("click", function () {
          dockApi.selectTrack(i, false);
          dock.scrollIntoView({ behavior: "smooth", block: "nearest" });
        });
        chip.addEventListener("click", function () {
          dockApi.selectTrack(i, true);
        });

        bindAudioEvents(inst);
        trackEntries.push(inst);
        awpInstances.push(inst);
      })(idx, tableAudios[idx]);
    }

    bindDeckControls(deckWrap, function () { return trackEntries[activeIdx]; });

    var hotSwitchBtn = dockTop.querySelector("[data-hot-switch]");
    if (hotSwitchBtn) {
      hotSwitchBtn.addEventListener("click", function () {
        if (trackEntries.length < 2) return;
        var next = altIdx === activeIdx ? ((activeIdx + 1) % trackEntries.length) : altIdx;
        dockApi.selectTrack(next, true);
      });
    }

    dockApi.selectTrack(0, false);
  }

  function wireStandaloneABGroups(standaloneList) {
    if (!standaloneList || standaloneList.length < 2) return;
    var groupsByKey = Object.create(null);
    var groupOrder = [];
    var parentMap = typeof Map !== "undefined" ? new Map() : null;

    for (var i = 0; i < standaloneList.length; i++) {
      var inst = standaloneList[i];
      var explicitGrp = (inst.audio && (inst.audio.dataset.audioGroup || inst.audio.dataset.abGroup)) || "";
      if (explicitGrp) {
        if (!groupsByKey[explicitGrp]) {
          groupsByKey[explicitGrp] = [];
          groupOrder.push(explicitGrp);
        }
        groupsByKey[explicitGrp].push(inst);
      } else if (parentMap && inst.root && inst.root.parentElement) {
        var par = inst.root.parentElement;
        if (!parentMap.has(par)) parentMap.set(par, []);
        parentMap.get(par).push(inst);
      }
    }

    var allGroups = [];
    for (var g = 0; g < groupOrder.length; g++) {
      if (groupsByKey[groupOrder[g]].length >= 2) allGroups.push(groupsByKey[groupOrder[g]]);
    }
    if (parentMap) {
      parentMap.forEach(function (arr) {
        if (arr.length >= 2) allGroups.push(arr);
      });
    }

    for (var k = 0; k < allGroups.length; k++) {
      (function (grp) {
        var firstWrap = grp[0].root;
        if (!firstWrap || !firstWrap.parentNode || firstWrap.previousElementSibling && firstWrap.previousElementSibling.classList.contains("oad-inline-ab-bar")) {
          return;
        }
        var cur = 0;
        var bar = document.createElement("div");
        bar.className = "oad-inline-ab-bar";
        bar.innerHTML =
          '<span class="oad-inline-ab-info">' +
            escHtml(IS_EN ? ("A/B Blind Comparison (" + grp.length + " tracks)") : ("同组 A/B 盲听对照（共 " + grp.length + " 段）")) +
          "</span>" +
          '<button type="button" class="oad-ab-hot-btn">' +
            escHtml(IS_EN ? "⇄ Hot-Switch A ⇄ B (15ms)" : "⇄ 一键同时间戳 A/B 热切 (15ms)") +
          "</button>";
        firstWrap.parentNode.insertBefore(bar, firstWrap);

        bar.querySelector(".oad-ab-hot-btn").addEventListener("click", function () {
          var activeNow = -1;
          for (var j = 0; j < grp.length; j++) {
            if (grp[j].audio && !grp[j].audio.paused) { activeNow = j; break; }
          }
          var fromIdx = activeNow !== -1 ? activeNow : cur;
          var toIdx = (fromIdx + 1) % grp.length;
          cur = toIdx;
          crossfadeSwitch(grp[fromIdx], grp[toIdx]);
          showToast(IS_EN
            ? ("Switched to " + grp[toIdx].label + " (15ms crossfade)")
            : ("已同时间戳热切至：" + grp[toIdx].label));
        });
      })(allGroups[k]);
    }
  }

  function initAudioPlayers() {
    initAudioMessageBridge();
    var audios = Array.prototype.slice.call(document.querySelectorAll("audio"));
    if (!audios.length) return;

    if (!document._omniAudioPlayMutexBound) {
      document._omniAudioPlayMutexBound = true;
      document.addEventListener("play", function (e) {
        var target = e.target;
        if (!target || target.tagName !== "AUDIO") return;
        broadcastIframeAudioPause(null, "host-audio");
        if (crossfadingAudio && crossfadingAudio.has(target)) return;
        document.querySelectorAll("audio").forEach(function (other) {
          if (other !== target && !other.paused && !(crossfadingAudio && crossfadingAudio.has(other))) {
            try { other.pause(); } catch (_e) {}
          }
        });
      }, true);
    }

    if (window.location.protocol === "file:" && !document.querySelector(".awp-file-warn")) {
      var warn = document.createElement("div");
      warn.className = "awp-file-warn";
      warn.innerHTML = IS_EN
        ? 'Opened via <code>file://</code>: some browsers restrict local audio seeking. Run <code>python3 scripts/serve_site.py</code> for full HTTP 206 waveform scrubbing.'
        : '当前通过 <code>file://</code> 打开页面，部分浏览器不支持本地音频拖动跳播；建议运行 <code>python3 scripts/serve_site.py</code> 启动支持 HTTP 206 的本地预览服务。';
      var warnAnchor = audios[0].closest(".table-wrap") || audios[0];
      if (warnAnchor && warnAnchor.parentNode) {
        warnAnchor.parentNode.insertBefore(warn, warnAnchor);
      }
    }

    var upgradeAll = function () {
      var tableMap = typeof Map !== "undefined" ? new Map() : null;
      var standalones = [];

      for (var i = 0; i < audios.length; i++) {
        var a = audios[i];
        if (a.dataset.awpReady === "1") continue;
        var td = a.closest ? a.closest("td") : null;
        var tbl = td ? td.closest("table") : null;
        if (tbl && tableMap) {
          if (!tableMap.has(tbl)) tableMap.set(tbl, []);
          tableMap.get(tbl).push(a);
        } else {
          var inst = upgradeStandaloneAudio(a);
          if (inst) standalones.push(inst);
        }
      }

      if (tableMap) {
        tableMap.forEach(function (tblAudios, tblEl) {
          upgradeTableAudioGroup(tblEl, tblAudios);
        });
      }
      wireStandaloneABGroups(standalones);
    };

    var applyPeaks = function (payload) {
      if (payload && payload.files && typeof payload.files === "object") {
        audioPeaksMap = payload.files;
      } else if (payload && typeof payload === "object") {
        audioPeaksMap = payload;
      }
      upgradeAll();
      if (audioPeaksMap) {
        for (var i = 0; i < awpInstances.length; i++) {
          var inst = awpInstances[i];
          var rec = audioPeaksMap[inst.relKey];
          if (rec) {
            if (Array.isArray(rec.peaks) && rec.peaks.length) {
              inst.peaks = rec.peaks;
              inst.peaksHydrated = true;
            }
            if (Number(rec.duration_sec) > 0) {
              inst.metaDur = Number(rec.duration_sec);
            }
            if (Number(rec.sample_rate) > 0) {
              inst.sr = Number(rec.sample_rate);
              inst.channels = Number(rec.channels) || 1;
              if (inst.metaEl) inst.metaEl.textContent = formatAudioMeta(inst.sr, inst.channels);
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

    upgradeAll();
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

  /* ---------------- 9. Click-Triggered 2-Line Formula-Free Term Popover (No Hover) ---------------- */

  var glossaryIndex = Object.create(null);
  var glossaryCatLabels = Object.create(null);
  var popoverEl = null;
  var activePopoverTrigger = null;
  var popoverOpenScrollY = 0;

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
          plain: tip.plain || tip.def || "",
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

  function stripFormulaForPopover(raw) {
    var s = String(raw || "")
      .replace(/\$\$[\s\S]*?\$\$/g, "")
      .replace(/\$[^$\n]+?\$/g, "")
      .replace(/\\\([\s\S]*?\\\)/g, "")
      .replace(/\\\[[\s\S]*?\\\]/g, "")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/\*\*([^*]+)\*\*/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/\s+/g, " ")
      .trim();
    if (!s) return "";
    if (IS_EN) {
      var firstEn = s.split(/(?<=[.!?])\s+/)[0] || s;
      var words = firstEn.split(/\s+/);
      if (words.length > 22) return words.slice(0, 22).join(" ") + "...";
      return firstEn;
    }
    var firstZh = s.split(/[。！？]/)[0] || s;
    if (firstZh.length > 36) return firstZh.slice(0, 36) + "…";
    return firstZh;
  }

  function ensureTermPopover() {
    if (popoverEl) return popoverEl;
    popoverEl = document.createElement("div");
    popoverEl.className = "term-popover";
    popoverEl.setAttribute("role", "region");
    popoverEl.setAttribute("aria-label", IS_EN ? "Term quick explanation" : "术语白话速释");
    popoverEl.hidden = true;
    document.body.appendChild(popoverEl);
    return popoverEl;
  }

  function hideTermPopover(restoreFocus) {
    if (popoverEl) {
      popoverEl.classList.remove("is-open");
      popoverEl.hidden = true;
    }
    if (activePopoverTrigger) {
      activePopoverTrigger.setAttribute("aria-expanded", "false");
      var prev = activePopoverTrigger;
      activePopoverTrigger = null;
      if (restoreFocus && typeof prev.focus === "function") {
        try { prev.focus(); } catch (_e) {}
      }
    }
  }

  function showTermPopover(triggerEl, entry) {
    if (!entry || !triggerEl) return;
    if (activePopoverTrigger === triggerEl && popoverEl && !popoverEl.hidden) {
      hideTermPopover(false);
      return;
    }
    if (activePopoverTrigger && activePopoverTrigger !== triggerEl) {
      activePopoverTrigger.setAttribute("aria-expanded", "false");
    }

    var pop = ensureTermPopover();
    while (pop.firstChild) pop.removeChild(pop.firstChild);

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
    var rawPlain = IS_EN
      ? (entry.plain_en || entry.plain || entry.def_en || entry.def || entry.short || entry.summary || entry.definition || entry.desc || "")
      : (entry.plain_zh || entry.plain || entry.def_zh || entry.def || entry.short || entry.summary || entry.definition || entry.desc || "");
    var plainText = stripFormulaForPopover(rawPlain) || (IS_EN ? "See glossary entry for full context." : "详见术语词典完整说明。");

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

    // Line 1: Plain-language single sentence (formula-free, pure DOM API)
    var line1 = document.createElement("div");
    line1.className = "term-popover-line1";
    var titleStrong = document.createElement("strong");
    titleStrong.className = "term-popover-title";
    titleStrong.textContent = title;
    line1.appendChild(titleStrong);
    line1.appendChild(document.createTextNode((IS_EN ? ": " : "：") + plainText));
    pop.appendChild(line1);

    // Line 2: Primary chapter/category + Glossary link
    var line2 = document.createElement("div");
    line2.className = "term-popover-line2";
    var refSpan = document.createElement("span");
    refSpan.className = "term-popover-ref";
    var refText = entry.ref ? ((IS_EN ? "Ref: " : "主责：") + entry.ref) : cat;
    refSpan.textContent = refText;
    line2.appendChild(refSpan);

    if (isSafeHref(href)) {
      var link = document.createElement("a");
      link.className = "term-popover-link";
      link.href = href;
      link.textContent = IS_EN ? "Glossary →" : "词典详情 →";
      line2.appendChild(link);
    }
    pop.appendChild(line2);

    pop.hidden = false;
    pop.classList.add("is-open");
    activePopoverTrigger = triggerEl;
    activePopoverTrigger.setAttribute("aria-expanded", "true");
    popoverOpenScrollY = window.scrollY || document.documentElement.scrollTop || 0;

    var r = triggerEl.getBoundingClientRect();
    var tw = pop.offsetWidth || 320;
    var th = pop.offsetHeight || 76;
    var left = Math.max(12, Math.min(window.innerWidth - tw - 12, r.left));
    var top = (r.bottom + 8 + th <= window.innerHeight) ? (r.bottom + 8) : Math.max(12, r.top - th - 8);
    pop.style.left = left + "px";
    pop.style.top = top + "px";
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
      if (el.tagName !== "A" && el.tagName !== "BUTTON") {
        if (!el.hasAttribute("role")) el.setAttribute("role", "button");
        if (!el.hasAttribute("tabindex")) el.setAttribute("tabindex", "0");
      }
      el.setAttribute("aria-expanded", "false");

      el.addEventListener("click", function (e) {
        if (el.tagName !== "A") {
          e.preventDefault();
          e.stopPropagation();
          showTermPopover(el, entry);
        }
      });
      el.addEventListener("keydown", function (e) {
        if (el.tagName === "A") return;
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          showTermPopover(el, entry);
        }
      });
    };

    document.querySelectorAll("[data-term], [data-symbol], .term-trigger").forEach(function (el) {
      var key = el.dataset.term || el.dataset.symbol || el.textContent;
      bindTrigger(el, key);
    });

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

    document.addEventListener("click", function (e) {
      if (!popoverEl || popoverEl.hidden) return;
      if (popoverEl.contains(e.target)) return;
      if (activePopoverTrigger && activePopoverTrigger.contains(e.target)) return;
      hideTermPopover(false);
    });

    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && popoverEl && !popoverEl.hidden) {
        hideTermPopover(true);
      }
    });

    window.addEventListener("scroll", function () {
      if (popoverEl && !popoverEl.hidden) {
        var curY = window.scrollY || document.documentElement.scrollTop || 0;
        if (Math.abs(curY - popoverOpenScrollY) > 120) {
          hideTermPopover(false);
        }
      }
    }, { passive: true });
  }

  /* ---------------- 10. Click-to-Activate Micro-Simulators ---------------- */

  var simHeightListenerBound = false;
  var simResizeTimer = null;

  function requestOpenSimHeights() {
    document.querySelectorAll(".sim-embed-card.is-active .sim-embed-iframe").forEach(function (iframe) {
      try {
        if (iframe.contentWindow) {
          iframe.contentWindow.postMessage({ type: "omni-request-height" }, "*");
        }
      } catch (_e) {}
    });
  }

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
            var clamped = Math.min(Math.max(460, Math.ceil(h) + 24), 8000);
            frames[i].style.height = clamped + "px";
            break;
          }
        }
      });
      window.addEventListener("resize", function () {
        clearTimeout(simResizeTimer);
        simResizeTimer = setTimeout(requestOpenSimHeights, 150);
      });
    }

    document.querySelectorAll(".sim-embed-card[data-sim-src]").forEach(function (card) {
      var btn = card.querySelector(".sim-activate-btn");
      var stage = card.querySelector(".sim-embed-stage");
      if (!btn || !stage) return;
      btn.addEventListener("click", function () {
        var active = card.classList.toggle("is-active");
        if (active) {
          var existingIframe = stage.querySelector("iframe");
          if (!existingIframe) {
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
          } else {
            try {
              if (existingIframe.contentWindow) {
                existingIframe.contentWindow.postMessage({ type: "omni-request-height" }, "*");
              }
            } catch (_e) {}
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

  /* ---------------- 11. Topbar Controls & Mobile Drawer ---------------- */

  function initSiteControls() {
    document.querySelectorAll("[data-toggle-theme]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var cur = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        applyTheme(cur, true);
      });
    });

    // Global content zoom controls (+ / - / 100% reset + Alt+/-/=/0 shortcuts)
    syncZoomControlsUI(getContentZoom());
    document.querySelectorAll("[data-zoom-step]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var step = parseInt(btn.getAttribute("data-zoom-step") || "0", 10);
        if (step !== 0) stepContentZoom(step, true);
      });
    });
    document.querySelectorAll("[data-zoom-reset]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyContentZoom(100, true, true);
      });
    });
    document.addEventListener("keydown", function (e) {
      if (!e.altKey || e.ctrlKey || e.metaKey) return;
      var target = e.target;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT" || target.isContentEditable)) {
        return;
      }
      if (e.key === "=" || e.key === "+") {
        e.preventDefault();
        stepContentZoom(1, true);
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        stepContentZoom(-1, true);
      } else if (e.key === "0") {
        e.preventDefault();
        applyContentZoom(100, true, true);
      }
    });

    ensureReadingDepthBar();
    document.querySelectorAll("button[data-reading-depth], .depth-pill[data-reading-depth]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var mode = btn.getAttribute("data-reading-depth");
        applyReadingDepth(mode, true);
        var msgMap = IS_EN
          ? {
              beginner: "Foundations mode: hiding advanced derivations",
              delta: "LLM Delta mode: spotlighting Audio-Delta & collapsing basic recaps",
              full: "Full Research mode: expanded all technical details"
            }
          : {
              beginner: "已切换「零基础精读」：自动折叠高阶推导与扩展块",
              delta: "已切换「LLM 工程师 Delta」：高亮差分通道并折叠基础回顾",
              full: "已切换「研究全量」：展开完整推导与全部技术细节"
            };
        showToast(msgMap[mode] || "");
      });
    });

    document.querySelectorAll("[data-reading-depth-reset]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyReadingDepth(btn.getAttribute("data-reading-depth-reset") || "full", true);
        showToast(IS_EN ? "Switched to Full Research mode" : "已切回「研究全量」模式");
      });
    });

    document.querySelectorAll("[data-toggle-beginner]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var on = document.documentElement.dataset.readingDepth !== "beginner";
        applyReadingDepth(on ? "beginner" : "full", true);
        showToast(IS_EN
          ? (on ? "Foundations mode active" : "Full Research mode active")
          : (on ? "已切至零基础精读模式" : "已切回研究全量模式"));
      });
    });

    document.querySelectorAll("[data-toggle-reading-mode]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var curMode = document.documentElement.dataset.readingMode === "full" ? "full" : "compact";
        var nextMode = curMode === "full" ? "compact" : "full";
        applyReadingMode(nextMode, true);
        showToast(IS_EN
          ? (nextMode === "full" ? "Full mode: expanded all deep math & elective blocks" : "Compact mode: collapsed skippable math blocks")
          : (nextMode === "full" ? "已切至「完整展开」：展开全部数学深潜与选修块" : "已切至「精简阅读」：自动收起数学深潜与选修块"));
      });
    });

    document.querySelectorAll("[data-toggle-proofs]").forEach(function (btn) {
      btn.addEventListener("click", function () { togglePageProofs(btn); });
    });

    document.querySelectorAll("[data-select-track]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        setActiveTrack(btn.getAttribute("data-select-track"), false);
      });
    });

    // Exclusive topbar dropdowns (retained if any page uses them) + Escape close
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

    // Mobile rail drawer (<= 960px dynamic role="dialog" + aria-modal + focus trap & restore)
    var rail = document.querySelector(".sidebar, .rail");
    var backdrop = document.querySelector(".drawer-backdrop");
    var lastRailTrigger = null;
    var railCloseBtn = null;
    if (rail && !backdrop) {
      backdrop = document.createElement("div");
      backdrop.className = "drawer-backdrop";
      document.body.appendChild(backdrop);
    }
    if (rail) {
      railCloseBtn = rail.querySelector(".sidebar-close-btn");
      if (!railCloseBtn) {
        railCloseBtn = document.createElement("button");
        railCloseBtn.type = "button";
        railCloseBtn.className = "sidebar-close-btn";
        railCloseBtn.setAttribute("aria-label", IS_EN ? "Close navigation drawer" : "关闭目录抽屉");
        railCloseBtn.textContent = IS_EN ? "✕ Close Menu" : "✕ 关闭目录";
        rail.insertBefore(railCloseBtn, rail.firstChild);
      }
    }

    var isMobileDrawerViewport = function () {
      return window.innerWidth <= 960;
    };

    var getRailFocusables = function () {
      if (!rail) return [];
      var nodes = rail.querySelectorAll('a[href], button:not([disabled]), select:not([disabled]), input:not([disabled]), summary, [tabindex]:not([tabindex="-1"])');
      var out = [];
      for (var i = 0; i < nodes.length; i++) {
        if (nodes[i].offsetParent !== null) out.push(nodes[i]);
      }
      return out;
    };

    var closeRail = function (restoreFocus) {
      if (!rail) return;
      var wasOpen = rail.classList.contains("open");
      rail.classList.remove("open");
      rail.removeAttribute("aria-modal");
      if (rail.getAttribute("role") === "dialog") {
        rail.removeAttribute("role");
      }
      if (backdrop) backdrop.classList.remove("open");
      document.documentElement.classList.remove("omni-drawer-open");
      document.querySelectorAll("[data-toggle-rail]").forEach(function (b) {
        b.setAttribute("aria-expanded", "false");
      });
      if (wasOpen && restoreFocus !== false && lastRailTrigger && typeof lastRailTrigger.focus === "function") {
        try { lastRailTrigger.focus(); } catch (_e) {}
      }
      lastRailTrigger = null;
    };

    var openRail = function (triggerEl) {
      if (!rail) return;
      lastRailTrigger = triggerEl || document.activeElement || null;
      rail.classList.add("open");
      var dr = rail.querySelector(".sidebar-drawer");
      if (dr) dr.open = true;
      if (backdrop) backdrop.classList.add("open");
      document.querySelectorAll("[data-toggle-rail]").forEach(function (b) {
        b.setAttribute("aria-expanded", "true");
      });
      if (isMobileDrawerViewport()) {
        rail.setAttribute("role", "dialog");
        rail.setAttribute("aria-modal", "true");
        if (!rail.getAttribute("aria-label")) {
          rail.setAttribute("aria-label", IS_EN ? "Navigation drawer" : "全书九卷目录抽屉");
        }
        document.documentElement.classList.add("omni-drawer-open");
        if (railCloseBtn && typeof railCloseBtn.focus === "function") {
          try { railCloseBtn.focus(); } catch (_e) {}
        }
      }
    };

    if (railCloseBtn) {
      railCloseBtn.addEventListener("click", function () { closeRail(true); });
    }
    document.querySelectorAll("[data-toggle-rail]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        if (!rail) return;
        if (rail.classList.contains("open")) {
          closeRail(true);
        } else {
          openRail(btn);
        }
      });
    });
    if (backdrop) backdrop.addEventListener("click", function () { closeRail(true); });
    window.addEventListener("resize", function () {
      if (rail && !isMobileDrawerViewport()) {
        if (rail.classList.contains("open") || rail.hasAttribute("aria-modal")) {
          closeRail(false);
        }
      }
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") {
        if (rail && rail.classList.contains("open")) closeRail(true);
        document.querySelectorAll("details.topnav-dropdown[open]").forEach(function (m) { m.open = false; });
      } else if (e.key === "Tab" && rail && rail.classList.contains("open") && rail.getAttribute("aria-modal") === "true") {
        var focusables = getRailFocusables();
        if (!focusables.length) return;
        var first = focusables[0];
        var last = focusables[focusables.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    });
  }

  /* ---------------- Boot ---------------- */

  function boot() {
    applyTrackFromUrl();
    var st = loadProgressState();
    var savedTheme = "light";
    try {
      savedTheme = localStorage.getItem(THEME_KEY) || document.documentElement.dataset.theme || "light";
    } catch (_e) {}

    applyTheme(savedTheme, false);
    initSiteControls();
    applyReadingDepth(st.readingDepth, false);
    applyReadingMode(resolveInitialReadingMode(), false);

    initAccordionSidebar();
    initChapterCompletionBar();
    updateTrackAwarePager();
    recordLastVisited(0);
    renderHomeResumeBanner();

    window.addEventListener("omni:progress-change", function (ev) {
      if (ev && ev.detail && ev.detail.source === "site-js") return;
      loadProgressState(true);
      refreshSidebarTrackUI();
      refreshCompletionBarUI();
      updateTrackAwarePager();
    });
    window.addEventListener("storage", function (ev) {
      if (ev && ev.key === ZOOM_KEY) {
        applyContentZoom(ev.newValue || 100, false, false);
        return;
      }
      if (ev && ev.key && ev.key !== PROGRESS_KEY && ev.key !== TRACK_COMPAT_KEY) return;
      loadProgressState(true);
      refreshSidebarTrackUI();
      refreshCompletionBarUI();
      updateTrackAwarePager();
    });

    bindPrintAndMathFit();
    if (!watchMathStartup()) {
      scheduleFitWideDisplayMath();
    }
    bindAnchorNavigation();
    initReadingProgressAndScrollSpy();
    initImageLightbox();
    initAudioMessageBridge();
    initAudioPlayers();
    initGlossaryTooltips();
    initSimEmbeds();
  }

  var OmniAcousticDeck = {
    init: initAudioPlayers,
    pauseAll: function () { pauseAllAudioExcept(null, false); },
    crossfadeSwitch: crossfadeSwitch,
    getInstances: function () { return awpInstances.slice(); }
  };

  var OmniProgress = {
    STORAGE_KEY: PROGRESS_KEY,
    TRACKS: getTracksMap(),
    getTracks: getTracksMap,
    getState: loadProgressState,
    setTrack: setActiveTrack,
    setDepth: applyReadingDepth,
    setReadingMode: applyReadingMode,
    markCompleted: setChapterCompleted,
    isCompleted: isChapterCompleted
  };

  root.OmniAcousticDeck = OmniAcousticDeck;
  root.OmniProgress = OmniProgress;
  root.OmniSite = {
    escHtml: escHtml,
    fmtRich: fmtRich,
    showToast: showToast,
    applyTheme: applyTheme,
    getContentZoom: getContentZoom,
    applyContentZoom: applyContentZoom,
    stepContentZoom: stepContentZoom,
    applyBeginnerMode: applyBeginnerMode,
    applyReadingDepth: applyReadingDepth,
    applyReadingMode: applyReadingMode,
    togglePageProofs: togglePageProofs,
    fitWideDisplayMath: fitWideDisplayMath,
    ensureArchiveOpenForTarget: ensureArchiveOpenForTarget,
    jumpTo: jumpToTarget,
    pauseAllAudio: function () { pauseAllAudioExcept(null, false); },
    initAudioPlayers: initAudioPlayers,
    OmniAcousticDeck: OmniAcousticDeck,
    OmniProgress: OmniProgress
  };
  root.escHtml = root.escHtml || escHtml;
  root.fmtRich = root.fmtRich || fmtRich;
  root.fitWideDisplayMath = fitWideDisplayMath;
  root.ensureArchiveOpenForTarget = root.ensureArchiveOpenForTarget || ensureArchiveOpenForTarget;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot, { once: true });
  } else {
    boot();
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
