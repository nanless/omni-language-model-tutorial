/* Bilingual 6-Tab Interactive Ecosystem Workbench & Live Cost Calculator
 * Unified ZH/EN frontend script: auto-localizes via [data-lang="zh|en"] or <html lang>.
 * Decision-priority 6-tab layout (compatible with both v1 5-tab and v2 6-tab HTML mounts).
 * Zero-CDN, pure DOM API (zero innerHTML), strict escHtml & URL validation.
 */
(function (root) {
  "use strict";

  /* ---------------- Security & Formatting Helpers ---------------- */

  function escHtml(raw) {
    if (raw === null || raw === undefined) return "";
    return String(raw)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function isSafeHref(raw) {
    if (typeof raw !== "string") return false;
    var u = raw.trim();
    if (!u) return false;
    for (var i = 0; i < u.length; i++) {
      var c = u.charCodeAt(i);
      if (c <= 0x1f || c === 0x7f) return false;
    }
    if (u.indexOf("//") === 0 || u.indexOf("\\\\") === 0 || u.indexOf("/\\") === 0) {
      return false;
    }
    var low = u.toLowerCase();
    if (
      low.indexOf("javascript:") === 0 ||
      low.indexOf("data:") === 0 ||
      low.indexOf("vbscript:") === 0
    ) {
      return false;
    }
    return true;
  }

  function norm(s) {
    return String(s || "").toLowerCase().trim();
  }

  function fmtUsd(v, digits) {
    var d = typeof digits === "number" ? digits : 4;
    return "$" + Number(v || 0).toFixed(d);
  }

  function fmtMoney(v) {
    return "$" + Math.round(Number(v || 0)).toLocaleString("en-US");
  }

  function resolveTabAlias(rawHash, hasOpsPanel) {
    var sixthId = hasOpsPanel ? "tab-ops" : "tab-repos";
    var h = String(rawHash || "").replace(/^#/, "").trim().toLowerCase();
    var aliases = {
      "tab-wizard": "tab-wizard",
      "wizard": "tab-wizard",
      "tab-pricing": "tab-pricing",
      "pricing": "tab-pricing",
      "tab-cost": "tab-pricing",
      "tab-calculator": "tab-pricing",
      "tab-sota": "tab-sota",
      "sota": "tab-sota",
      "tab-datasets": "tab-datasets",
      "datasets": "tab-datasets",
      "benchmarks": "tab-datasets",
      "corpora": "tab-datasets",
      "tab-license": "tab-license",
      "license": "tab-license",
      "tab-metrics": "tab-metrics",
      "metrics": "tab-metrics",
      "tab-ops": sixthId,
      "ops": sixthId,
      "tab-repos": sixthId,
      "repos": sixthId,
      "tab-lifecycle": sixthId,
      "tab-sunset": sixthId,
      "tab-changelog": sixthId
    };
    return aliases[h] || "";
  }

  var CHAPTER_LINK_ALIASES = {
    ch_overview: "overview",
    ch_quickstart: "quickstart",
    ch_math: "math",
    ch_problem: "problem",
    ch_frontend: "frontend",
    ch_codec: "codec",
    ch_asr: "asr",
    ch_tts: "tts",
    ch_omni: "omni",
    ch_reasoning: "understanding",
    ch_understanding: "understanding",
    ch_music_av: "audiogen",
    ch_audiogen: "audiogen",
    ch_duplex: "duplex",
    ch_agent: "agent",
    ch_data: "data",
    ch_sft: "sft",
    ch_rl: "rl",
    ch_serving: "serving",
    ch_evaluation: "evaluation",
    ch_safety: "safety",
    ch_diffusion: "diffusion",
    ch_spatial: "spatial",
    ch_embodied: "embodied",
    ch_clinical: "clinical",
    hb_index: "research/index.html",
    hb_codecs: "research/01_codecs_and_tokenizers.html",
    hb_asr_tts: "research/02_asr_tts_and_omni_models.html",
    hb_training: "research/03_training_sft_and_rl_recipes.html",
    hb_serving: "research/04_serving_edge_and_voice_agents.html",
    hb_labs: "research/05_exercises_audio_and_labs.html",
    hb_benchmarks: "research/06_benchmarks_errata_and_licenses.html",
    hb_capstone: "research/07_capstone_voice_agent_and_omni_sft.html"
  };

  function extractHrefFromChapterEntry(entry) {
    if (!entry) return "";
    if (typeof entry === "string") return entry.trim();
    if (typeof entry === "object") {
      if (typeof entry.html === "string" && entry.html.trim()) return entry.html.trim();
      if (typeof entry.href === "string" && entry.href.trim()) return entry.href.trim();
    }
    return "";
  }

  function lookupChapterLinkDirect(key, chapterLinks) {
    if (!key || !chapterLinks || typeof chapterLinks !== "object") return "";
    if (chapterLinks.by_topic && typeof chapterLinks.by_topic === "object") {
      var fromTopic = extractHrefFromChapterEntry(chapterLinks.by_topic[key]);
      if (fromTopic) return fromTopic;
    }
    if (chapterLinks.by_id && typeof chapterLinks.by_id === "object") {
      var fromId = extractHrefFromChapterEntry(chapterLinks.by_id[key]);
      if (fromId) return fromId;
    }
    if (key !== "by_topic" && key !== "by_id") {
      var fromTop = extractHrefFromChapterEntry(chapterLinks[key]);
      if (fromTop) return fromTop;
    }
    return "";
  }

  function lookupChapterLink(key, chapterLinks) {
    var k = String(key || "").trim();
    if (!k) return "";
    var direct = lookupChapterLinkDirect(k, chapterLinks);
    if (direct) return direct;
    var alias = CHAPTER_LINK_ALIASES[k] || CHAPTER_LINK_ALIASES[k.toLowerCase()];
    if (alias) {
      var viaAlias = lookupChapterLinkDirect(alias, chapterLinks);
      if (viaAlias) return viaAlias;
      if (/\.html(?:[?#]|$)/i.test(alias) || alias.indexOf("/") !== -1) {
        return alias;
      }
    }
    return "";
  }

  function extractDatasetsItems(raw) {
    if (Array.isArray(raw)) return raw;
    if (raw && typeof raw === "object" && Array.isArray(raw.items)) return raw.items;
    return [];
  }

  function resolveDynamicLinkHref(linkObj, chapterLinks, assetPrefix, repoPrefix, isEn) {
    var raw = "";
    if (linkObj && typeof linkObj === "object") {
      if (linkObj.chapter_key) {
        raw = lookupChapterLink(linkObj.chapter_key, chapterLinks);
      }
      if (!raw && linkObj.href) {
        raw = lookupChapterLink(linkObj.href, chapterLinks);
      }
      if (!raw) raw = String(linkObj.href || "");
    } else {
      var keyStr = String(linkObj || "").trim();
      raw = lookupChapterLink(keyStr, chapterLinks) || keyStr;
    }
    raw = raw.trim();
    if (!raw) return "";
    if (/^(?:https?:\/\/|#)/i.test(raw)) return raw;
    if (raw.indexOf("assets/readme/lab/") !== -1) {
      var labRel = raw.replace(/^(?:\.\.\/)+/, "").replace(/^\/+/, "");
      var out = (repoPrefix || "../") + labRel;
      if (isEn && out.indexOf("lang=") === -1) {
        out += (out.indexOf("?") === -1 ? "?lang=en" : "&lang=en");
      }
      return out;
    }
    if (/^\.\.?\//.test(raw) || /^\//.test(raw)) return raw;
    return (assetPrefix || "") + raw;
  }

  var GPU_SKU_PROFILES = {
    default: {
      id: "default",
      label_zh: "默认参考（2×H100-80GB HA 口径）",
      label_en: "Default Reference (Dual-H100 HA baseline)",
      fixedPerNodeUsd: 0,
      maxConcurrencyPerNode: 40,
      marginalUsdPerMin: 0.006,
      quantNote_zh: "按默认 MLOps + HA 固定基线核算",
      quantNote_en: "Baseline MLOps + HA fixed-cost floor"
    },
    l4_24g: {
      id: "l4_24g",
      label_zh: "1×L4-24GB（轻量级联 / W4A16）",
      label_en: "1x L4-24GB (Compact Cascade / W4A16)",
      fixedPerNodeUsd: 620,
      maxConcurrencyPerNode: 12,
      marginalUsdPerMin: 0.0045,
      quantNote_zh: "适合中小并发级联语音；不支持 30B+ 全模态",
      quantNote_en: "Suited for compact cascades; excludes 30B+ omni models"
    },
    a800_80g: {
      id: "a800_80g",
      label_zh: "1×A800-80GB（sm_80 · BF16 / W4A16 Marlin）",
      label_en: "1x A800-80GB (sm_80 · BF16 / W4A16 Marlin)",
      fixedPerNodeUsd: 1650,
      maxConcurrencyPerNode: 28,
      marginalUsdPerMin: 0.0052,
      quantNote_zh: "Ampere sm_80 用 BF16 或 W4A16/W8A16 Marlin（不强启原生 FP8）",
      quantNote_en: "Ampere sm_80 uses BF16 or W4A16/W8A16 Marlin (no native FP8)"
    },
    h100_80g: {
      id: "h100_80g",
      label_zh: "2×H100-80GB HA（FP8 高吞吐全双工）",
      label_en: "2x H100-80GB HA (FP8 High-Throughput Duplex)",
      fixedPerNodeUsd: 3600,
      maxConcurrencyPerNode: 64,
      marginalUsdPerMin: 0.0042,
      quantNote_zh: "双卡高可用冗余，支持原生全双工高并发",
      quantNote_en: "Dual-GPU HA redundancy for native full-duplex traffic"
    }
  };

  var DATASET_RAW_TRACK_TO_CANONICAL = {
    "T1_asr_multilingual": "track_1",
    "T2_frontend_meeting_sv_avsr": "track_1",
    "track_1_asr_meeting_sv": "track_1",
    "track_1": "track_1",
    "T3_audio_events_music_av": "track_2",
    "track_2_general_audio_paraling": "track_2",
    "track_2": "track_2",
    "track_3_reasoning_long_av": "track_3",
    "track_3": "track_3",
    "T4_paralinguistics_duplex_dialog": "track_4",
    "track_4_spoken_dialog_agent": "track_4",
    "track_4": "track_4",
    "track_5_full_duplex": "track_5",
    "track_5": "track_5",
    "T6_safety_spoof_clinical": "track_6",
    "track_6_safety_halluc_spoof": "track_6",
    "track_6": "track_6",
    "T5_tts_codec_mos": "track_7",
    "track_7_tts_codec_enhancement": "track_7",
    "track_7": "track_7"
  };

  var DATASET_TRACK_LABELS = {
    track_1: { zh: "Track 1 · ASR、多语、会议与声学前端", en: "Track 1 · ASR, Multilingual, Meeting & Front-End" },
    track_2: { zh: "Track 2 · 通用音频、声学事件与副语言", en: "Track 2 · General Audio, Events & Paralinguistics" },
    track_3: { zh: "Track 3 · 听觉推理、长音频与多模态理解", en: "Track 3 · Audio Reasoning, Long-Audio & Multimodal" },
    track_4: { zh: "Track 4 · 口语对话、副语言语料与语音智能体", en: "Track 4 · Spoken Dialogue, Paralinguistics & Voice Agents" },
    track_5: { zh: "Track 5 · 全双工实时交互与打断", en: "Track 5 · Full-Duplex Interaction & Turn-Taking" },
    track_6: { zh: "Track 6 · 安全、幻觉、防伪与临床无障碍", en: "Track 6 · Safety, Hallucination, Anti-Spoof & Clinical" },
    track_7: { zh: "Track 7 · 语音合成、神经编解码与语音增强", en: "Track 7 · TTS, Neural Codecs & Speech Enhancement" }
  };

  function normalizeDatasetTrackId(rawTrack) {
    var s = String(rawTrack || "").trim();
    if (!s) return "";
    if (DATASET_RAW_TRACK_TO_CANONICAL[s]) return DATASET_RAW_TRACK_TO_CANONICAL[s];
    var low = s.toLowerCase();
    if (DATASET_RAW_TRACK_TO_CANONICAL[low]) return DATASET_RAW_TRACK_TO_CANONICAL[low];
    var mNum = low.match(/^(?:track[\s_\-]?|t[\s_\-]?)?([1-7])(?:\b|_)/);
    if (mNum) return "track_" + mNum[1];
    return s;
  }

  function filterDatasetsBenchmarks(items, filters) {
    var list = extractDatasetsItems(items);
    var f = filters && typeof filters === "object" ? filters : {};
    var includeInactive = Boolean(f.includeInactive);
    var q = norm(f.query || "");
    var qTokens = q ? q.split(/\s+/).filter(Boolean) : [];
    var typeF = String(f.type || "ALL").toLowerCase();
    var trackRawF = String(f.track || "ALL").trim();
    var trackCanonF = trackRawF === "ALL" ? "ALL" : normalizeDatasetTrackId(trackRawF);
    var licF = String(f.license || "ALL").toLowerCase();
    var out = [];
    for (var i = 0; i < list.length; i++) {
      var it = list[i];
      if (!it || typeof it !== "object") continue;
      if (!includeInactive && (it.active === false || norm(it.status) === "retracted_tombstone")) continue;
      var itType = norm(it.type || it.kind || (String(it.id || "").toUpperCase().indexOf("B") === 0 ? "benchmark" : "corpus"));
      if (typeF !== "all" && itType !== typeF) continue;
      var itRawTrack = String(it.track || it.domain || "");
      var itTrackId = String(it.track_id || normalizeDatasetTrackId(itRawTrack));
      if (trackRawF !== "ALL" && itRawTrack !== trackRawF && itTrackId !== trackCanonF) continue;
      var itLight = norm(it.license_light || it.license_traffic_light || it.light || "");
      if (licF !== "all" && itLight !== licF) continue;
      if (qTokens.length) {
        var recipesStr = Array.isArray(it.eval_recipes) ? it.eval_recipes.join(" ") : String(it.eval_recipes || "");
        var blob = norm([
          it.id, it.name, it.name_zh, it.name_en,
          it.kind, it.type, it.task,
          it.finding_zh, it.finding_en,
          it.desc_zh, it.desc_en, it.plain_zh, it.plain_en,
          it.summary_zh, it.summary_en,
          it.tombstone_reason, it.status, it.catalog_origin, it.tier,
          it.languages, it.scale, it.track, it.track_id, it.track_label, it.domain,
          it.metrics, it.license, it.license_light, it.license_traffic_light,
          it.arxiv_id, it.arxiv, it.book_chapter, it.chapter_ref, recipesStr
        ].join(" "));
        var allMatched = true;
        for (var qt = 0; qt < qTokens.length; qt++) {
          if (blob.indexOf(qTokens[qt]) === -1) {
            allMatched = false;
            break;
          }
        }
        if (!allMatched) continue;
      }
      out.push(it);
    }
    return out;
  }

  /* ---------------- Scenario Selection Wizard Knowledge Base ---------------- */

  var WIZARD_RECIPES = [
    {
      id: "wz-duplex-api",
      scenes: ["voice_agent"],
      hardware: ["api_only", "single_24g", "datacenter_80g"],
      licenses: ["strict_commercial", "threshold_ok", "research_only"],
      languages: ["zh_en", "en_only", "multilingual"],
      light: "green",
      title_zh: "极速上线原生全双工 Voice Agent（零 GPU 商业 API 轨）",
      title_en: "Fast-Launch Native Full-Duplex Voice Agent (Zero-GPU Commercial API)",
      open_stack_zh: "编排控制面：LiveKit Agents (Apache-2.0) / Pipecat (BSD-2) + Silero/FireRedVAD (Apache-2.0) + WebRTC AEC",
      open_stack_en: "Orchestration: LiveKit Agents (Apache-2.0) / Pipecat (BSD-2) + Silero/FireRedVAD (Apache-2.0) + WebRTC AEC",
      api_bench_zh: "纯语音低价首选 Meta Muse Realtime ($0.02/min)；长多轮低价用 Google gemini-live-1（95% 隐式缓存）；原生音视频用 OpenAI gpt-live-1.2 ($0.05–$0.07/min) 或 gemini-live-duplex-1 ($0.09–$0.105/min)。",
      api_bench_en: "Lowest audio-only S2S: Meta Muse Realtime ($0.02/min); cached multi-turn: Google gemini-live-1 (95% implicit cache); native AV: OpenAI gpt-live-1.2 ($0.05-$0.07/min) or gemini-live-duplex-1 ($0.09-$0.105/min).",
      latency_zh: "V2V 300–450 ms · 无需自购 GPU · 月通话 < 34.7 万分钟比双卡 HA 自建更省",
      latency_en: "V2V 300-450 ms · Zero GPU CapEx · Cheaper than dual-H100 HA below ~347k min/month",
      caveat_zh: "避坑：确认关闭旧版 gpt-realtime / whisper-1（2027 Q1 退市），并在真机外放环境验收 ERLE ≥ 20 dB 防自打断。",
      caveat_en: "Pitfall: Avoid retiring gpt-realtime / whisper-1 endpoints (Q1 2027 sunset) and verify ERLE >= 20 dB on real speakerphones.",
      links: [
        { chapter_key: "ch_duplex", label_zh: "全双工对话与打断", label_en: "Full-Duplex Dialogue", href: "35_full-duplex-16step-asrc-aec3.html" },
        { chapter_key: "ch_agent", label_zh: "Voice Agent 工程", label_en: "Voice Agents", href: "43_voice-agents-pda-speechrag-tco.html" },
        { chapter_key: "hb_capstone", label_zh: "HB-07 端到端实战手册", label_en: "HB-07 Capstone Handbook", href: "research/07_capstone_voice_agent_and_omni_sft.html" },
        { label_zh: "Lab 4 全双工打断台", label_en: "Lab 4 Full-Duplex Lab", href: "../assets/readme/lab/lab04_duplex_latency_bargein.html" }
      ]
    },
    {
      id: "wz-duplex-selfhost",
      scenes: ["voice_agent"],
      hardware: ["single_24g", "datacenter_80g"],
      licenses: ["strict_commercial", "threshold_ok", "research_only"],
      languages: ["zh_en", "en_only", "multilingual"],
      light: "yellow",
      title_zh: "私有化可控低延迟级联 / 全双工 Voice Agent（单卡或集群自建）",
      title_en: "Self-Hosted Low-Latency Cascaded / Full-Duplex Voice Agent",
      open_stack_zh: "严格可商用级联：LiveKit + FireRedVAD + Qwen3-ASR / Parakeet-TDT-0.6B-v3 (CC-BY-4.0) + Qwen3 LLM (Apache-2.0) + CosyVoice 3 / Kokoro-82M (Apache-2.0)；端到端全双工参照 MiniCPM-o 4.5 (Apache-2.0) / Moshi (CC-BY-4.0，注意 PersonaPlex 为 NVIDIA Open Model License)。",
      open_stack_en: "Commercial cascade: LiveKit + FireRedVAD + Qwen3-ASR / Parakeet-TDT-0.6B-v3 (CC-BY-4.0) + Qwen3 LLM (Apache-2.0) + CosyVoice 3 / Kokoro-82M (Apache-2.0); native duplex: MiniCPM-o 4.5 (Apache-2.0) / Moshi (CC-BY-4.0).",
      api_bench_zh: "对标 Budget WebRTC 级联 ($0.016–$0.020/min) 与 Standard PSTN 级联 ($0.035–$0.046/min)；vLLM-Omni FP8 在 H100 上边际算力可压至 ~$0.0033–$0.0048/min。",
      api_bench_en: "Benchmarks vs Budget WebRTC cascade ($0.016-$0.020/min) and Standard PSTN ($0.035-$0.046/min); self-hosted vLLM-Omni FP8 marginal compute reaches ~$0.0033-$0.0048/min on H100.",
      latency_zh: "级联 TTFA 420–650 ms / 原生全双工 V2V ~320 ms · 需 24 GB+ 显存",
      latency_en: "Cascade TTFA 420-650 ms / Native V2V ~320 ms · Requires 24 GB+ VRAM",
      caveat_zh: "避坑：切忌把声码器压到 INT4（会引入滋滋电流声），须采用“LLM INT4 + 声码器 FP16”异构量化；同时在 Tab 4 核验四层许可。",
      caveat_en: "Pitfall: Never quantize vocoders to INT4 (causes harsh buzzing); use heterogeneous LLM INT4 + Vocoder FP16 and audit 4-layer licenses in Tab 4.",
      links: [
        { chapter_key: "ch_agent", label_zh: "Voice Agent 工程", label_en: "Voice Agents", href: "43_voice-agents-pda-speechrag-tco.html" },
        { chapter_key: "ch_serving", label_zh: "流式服务与量化", label_en: "Serving & Edge", href: "41_streaming-serving-epd-cache-specdecode.html" },
        { label_zh: "Lab 6 量化显存预算台", label_en: "Lab 6 VRAM & Quant Lab", href: "../assets/readme/lab/lab06_quantization_vram_spatial.html" }
      ]
    },
    {
      id: "wz-asr-zh-en",
      scenes: ["asr"],
      hardware: ["single_24g", "datacenter_80g", "edge_cpu_8g", "api_only"],
      licenses: ["strict_commercial", "threshold_ok", "research_only"],
      languages: ["zh_en", "multilingual"],
      light: "green",
      title_zh: "中文与中英混说高精度 ASR（同口径开源主力）",
      title_en: "High-Accuracy Mandarin & Code-Switching ASR Stack",
      open_stack_zh: "开源主力：Qwen3-ASR-1.7B / 0.6B (Apache-2.0) · FireRedASR2-AED (Apache-2.0) · Fun-ASR-Nano / SenseVoice-Small (MIT/Apache-2.0) + FireRedVAD (Apache-2.0)；端侧轻量可选 Whisper-large-v3-turbo (MIT) 或 SenseVoice-Small。",
      open_stack_en: "Open stack: Qwen3-ASR-1.7B / 0.6B (Apache-2.0) · FireRedASR2-AED (Apache-2.0) · SenseVoice-Small (MIT/Apache-2.0) + FireRedVAD (Apache-2.0); edge fallback: Whisper-large-v3-turbo (MIT).",
      api_bench_zh: "商业对标：Rime STT ($0.002/min)、AssemblyAI Universal-Streaming ($0.0025/min)、Mistral Voxtral Mini Transcribe 3.1 ($0.0035/min)、OpenAI gpt-transcribe ($0.0045/min)、Deepgram Nova-3 ($0.0048–$0.0077/min)。",
      api_bench_en: "Commercial: Rime STT ($0.002/min), AssemblyAI Universal-Streaming ($0.0025/min), Mistral Voxtral Mini Transcribe 3.1 ($0.0035/min), OpenAI gpt-transcribe ($0.0045/min), Deepgram Nova-3 ($0.0048-$0.0077/min).",
      latency_zh: "流式首字 120–300 ms · RTF < 0.08（L4/4090 单卡可高并发）",
      latency_en: "Streaming first token 120-300 ms · RTF < 0.08 on L4/4090",
      caveat_zh: "避坑：中英混说严禁只报英文 WER，必须锁定统一归一化器并报 MER；LLM-ASR 静音段须配外部 VAD 防幻觉复读。",
      caveat_en: "Pitfall: Report MER with one locked text normalizer for code-switching; pair LLM-ASR with external VAD to suppress silence hallucinations.",
      links: [
        { chapter_key: "ch_asr", label_zh: "语音识别与说话人", label_en: "ASR & Speaker", href: "10_streaming-asr-core-algorithms.html" },
        { label_zh: "Sim-04 CTC/RNN-T/TDT", label_en: "Sim-04 CTC/RNN-T/TDT", href: "../assets/readme/lab/sim04_ctc_rnnt_lattice.html" },
        { label_zh: "Sim-12 WER/MER 归一化", label_en: "Sim-12 WER/MER Diff", href: "../assets/readme/lab/sim12_wer_cer_mer_diff.html" }
      ]
    },
    {
      id: "wz-asr-en-tdt",
      scenes: ["asr"],
      hardware: ["edge_cpu_8g", "single_24g", "datacenter_80g", "api_only"],
      licenses: ["strict_commercial", "threshold_ok", "research_only"],
      languages: ["en_only", "multilingual"],
      light: "green",
      title_zh: "英文/欧洲多语超高速 TDT 流式转写（低算力首选）",
      title_en: "Ultra-Fast English & European Streaming TDT ASR",
      open_stack_zh: "NVIDIA Parakeet-TDT-0.6B-v3 / Parakeet-Realtime-EOU-120m (CC-BY-4.0，可商用) · Canary-1B-v2 (CC-BY-4.0) · Voxtral Mini 3.1 / Realtime (Apache-2.0，2026-12-21)。",
      open_stack_en: "NVIDIA Parakeet-TDT-0.6B-v3 / Parakeet-Realtime-EOU-120m (CC-BY-4.0) · Canary-1B-v2 (CC-BY-4.0) · Voxtral Mini 3.1 / Realtime (Apache-2.0).",
      api_bench_zh: "商业对标：Deepgram Flux EN STT+EOT ($0.0065–$0.0077/min)、AssemblyAI Universal-Streaming ($0.0025/min)、Mistral Voxtral Realtime 3.1 ($0.008/min)。",
      api_bench_en: "Commercial: Deepgram Flux EN STT+EOT ($0.0065-$0.0077/min), AssemblyAI Universal-Streaming ($0.0025/min), Mistral Voxtral Realtime 3.1 ($0.008/min).",
      latency_zh: "TDT 跳帧加速比 2–3× · EOU 端点检测 120 ms · 4 GB 显存即可稳跑",
      latency_en: "TDT 2-3x frame-skip speedup · 120 ms EOU endpointing · Runs comfortably in 4 GB VRAM",
      caveat_zh: "避坑：Parakeet-TDT 强项在英文与欧洲 25 语，中文/中英混说请改选 Qwen3-ASR 或 FireRedASR2。",
      caveat_en: "Pitfall: Parakeet-TDT excels at English and 25 European languages; switch to Qwen3-ASR or FireRedASR2 for Mandarin code-switching.",
      links: [
        { chapter_key: "ch_asr", label_zh: "语音识别与 TDT", label_en: "ASR & TDT", href: "10_streaming-asr-core-algorithms.html" },
        { chapter_key: "hb_asr_tts", label_zh: "HB-02 ASR/TTS/Omni 手册", label_en: "HB-02 ASR/TTS/Omni", href: "research/02_asr_tts_and_omni_models.html" }
      ]
    },
    {
      id: "wz-tts-commercial",
      scenes: ["tts"],
      hardware: ["single_24g", "datacenter_80g", "edge_cpu_8g", "api_only"],
      licenses: ["strict_commercial", "threshold_ok", "research_only"],
      languages: ["zh_en", "en_only", "multilingual"],
      light: "green",
      title_zh: "严格可商用零样本语音合成与低延迟流式 TTS",
      title_en: "Commercial-Safe Zero-Shot & Streaming TTS Stack",
      open_stack_zh: "中文/双语首选 CosyVoice 3 (Apache-2.0) / Qwen3-TTS (Apache-2.0) / VoxCPM2 (Apache-2.0)；超轻端侧/CPU 首选 Kokoro-82M (Apache-2.0) / KittenTTS 2 (Apache-2.0)；英文表现力可选 Chatterbox (MIT) / Orpheus-3B (Apache-2.0)。",
      open_stack_en: "ZH/EN & Multilingual: CosyVoice 3 (Apache-2.0) / Qwen3-TTS (Apache-2.0) / VoxCPM2 (Apache-2.0); Ultra-light CPU: Kokoro-82M (Apache-2.0) / KittenTTS 2 (Apache-2.0); Expressive EN: Chatterbox (MIT).",
      api_bench_zh: "商业对标：Inworld TTS-2 ($0.002–$0.0041/通话分)、Mistral Voxtral Mini TTS 3.1 ($0.0053/通话分)、Google Gemini 3.8 Flash-Lite TTS ($0.0043–$0.0055/通话分，注意 2027-01-01 翻倍调价)、Cartesia Sonic-3 / ElevenLabs Flash v2.5。",
      api_bench_en: "Commercial: Inworld TTS-2 ($0.002-$0.0041/call-min), Mistral Voxtral Mini TTS 3.1 ($0.0053/call-min), Google Gemini 3.8 Flash-Lite TTS (doubles 2027-01-01), Cartesia Sonic-3 / ElevenLabs Flash v2.5.",
      latency_zh: "流式首音 TTFA 90–220 ms · 2–4 步 OT-CFM/MeanFlow 蒸馏可兼顾质感与速度",
      latency_en: "Streaming TTFA 90-220 ms · 2-4 NFE OT-CFM/MeanFlow distillation balances quality and speed",
      caveat_zh: "避坑：严防数据层与依赖层传染——Fish Speech S2 / IndexTTS2 / F5-TTS（Emilia CC-BY-NC）及 GPL phonemizer/espeak-ng 均在 Tab 4 标有红/黄灯提示！",
      caveat_en: "Pitfall: Audit data & dependency layers—Fish Speech S2, IndexTTS2, F5-TTS (Emilia NC), and GPL espeak-ng are flagged in Tab 4!",
      links: [
        { chapter_key: "ch_tts", label_zh: "语音生成与 OT-CFM", label_en: "TTS & OT-CFM", href: "06_discrete-quantization-neural-codecs-part1.html" },
        { label_zh: "Lab 3 流匹配与少步蒸馏", label_en: "Lab 3 Flow Matching Lab", href: "../assets/readme/lab/lab03_flow_matching_ode.html" }
      ]
    },
    {
      id: "wz-omni-understanding",
      scenes: ["omni"],
      hardware: ["single_24g", "datacenter_80g", "api_only"],
      licenses: ["strict_commercial", "threshold_ok", "research_only"],
      languages: ["zh_en", "en_only", "multilingual"],
      light: "green",
      title_zh: "全模态音视频理解、情绪/反讽听觉推理与长音频分析",
      title_en: "Omni-Modal Audio-Visual Understanding & Long-Audio Reasoning",
      open_stack_zh: "通用全模态：Qwen3-Omni-30B-A3B / Qwen3.5-Omni / MiniCPM-o 4.5 (Apache-2.0)；声学推理与副语言分析：Audio Flamingo 3 (NVIDIA OneWay NC，仅研究) / Step-Audio-R1 / MiMo-Audio-7B (Apache-2.0)；服务引擎：vLLM-Omni / SGLang-Omni (Apache-2.0)。",
      open_stack_en: "General Omni: Qwen3-Omni-30B-A3B / MiniCPM-o 4.5 (Apache-2.0); Acoustic reasoning: MiMo-Audio-7B (Apache-2.0) / Audio Flamingo 3 (NC research only); Serving: vLLM-Omni / SGLang-Omni (Apache-2.0).",
      api_bench_zh: "商业对标：Google gemini-live-1（1 FPS 视频 $0.015/min + 95% 缓存）、Alibaba qwen3.8-omni-flash-realtime、OpenAI gpt-live-1.2。",
      api_bench_en: "Commercial: Google gemini-live-1 (1 FPS video $0.015/min + 95% cache), Alibaba qwen3.8-omni-flash-realtime, OpenAI gpt-live-1.2.",
      latency_zh: "支持 10–60 分钟长音频与 3D TMRoPE 时空对齐 · 单卡 24 GB 可跑 7B–8B，80 GB 跑 MoE 30B-A3B",
      latency_en: "Handles 10-60 min audio with 3D TMRoPE · 7B-8B fits 24 GB; 30B-A3B MoE fits 80 GB",
      caveat_zh: "避坑：多流音频若不做 Delay Pattern / 帧率压缩直接展平，10 分钟即可撑爆 KV Cache 显存（见 Lab 2 反例）。",
      caveat_en: "Pitfall: Flattening multi-stream audio without Delay Pattern or rate reduction overflows KV VRAM within 10 minutes (see Lab 2).",
      links: [
        { chapter_key: "ch_omni", label_zh: "多流全模态架构", label_en: "Omni Architectures", href: "18_omni-backbone-multicodebook-tmrope.html" },
        { chapter_key: "ch_reasoning", label_zh: "音频理解与推理", label_en: "Audio Reasoning", href: "26_acoustic-reasoning-tools-long-memory.html" },
        { label_zh: "Lab 2 延迟模式与 TMRoPE", label_en: "Lab 2 Delay Pattern & TMRoPE", href: "../assets/readme/lab/lab02_delay_pattern_tmrope.html" }
      ]
    },
    {
      id: "wz-music-av",
      scenes: ["music_av"],
      hardware: ["single_24g", "datacenter_80g", "api_only"],
      licenses: ["strict_commercial", "threshold_ok", "research_only"],
      languages: ["zh_en", "en_only", "multilingual"],
      light: "yellow",
      title_zh: "音乐生成、视听拟音（V2A/Foley）与提示分离（SAM Audio）",
      title_en: "Music Generation, Video-to-Audio Foley & Prompted Separation",
      open_stack_zh: "全曲音乐：ACE-Step 1.5 (Apache-2.0) / DiffRhythm 2 (Apache-2.0) / HeartMuLa；视听拟音 V2A：MMAudio (MIT 代码，注意部分数据集限非商) / ThinkSound / OpenMOSS MOVA (Apache-2.0)；提示分离：Meta SAM Audio（SAM License，审慎核查商用条款）。",
      open_stack_en: "Full-song music: ACE-Step 1.5 (Apache-2.0) / DiffRhythm 2 (Apache-2.0); V2A Foley: MMAudio (MIT code, check data) / ThinkSound / MOVA (Apache-2.0); Separation: Meta SAM Audio (SAM License).",
      api_bench_zh: "商业对标：Google Lyria 4 ($0.10/曲, 48 kHz 立体声；替代已停服 lyria-realtime-exp)、ElevenLabs Music / SFX。",
      api_bench_en: "Commercial: Google Lyria 4 ($0.10/track, 48 kHz stereo; replaces shutdown lyria-realtime-exp), ElevenLabs Music / SFX.",
      latency_zh: "OT-CFM 8–25 NFE 或 2 步蒸馏可实现秒级全曲生成 · 音画同步须满足 ITU-R BT.1359 [-125, +45] ms",
      latency_en: "Seconds-level full-song synthesis via OT-CFM · Keep AV sync within ITU-R BT.1359 [-125, +45] ms",
      caveat_zh: "避坑：FAD 分数随样本量存在小样本偏置，跨系统必须报无偏外推 FAD_∞，且音频版权/声纹需叠加 C2PA 2.5 水印。",
      caveat_en: "Pitfall: Report unbiased FAD_inf rather than raw small-sample FAD, and embed C2PA 2.5 provenance watermarks for commercial media.",
      links: [
        { chapter_key: "ch_music_av", label_zh: "音乐、音效与视听生成", label_en: "Music, SFX & AV Gen", href: "59_elective-broadband-sfx-longform-music.html" },
        { label_zh: "Sim-13 水印与合规审计", label_en: "Sim-13 Watermark & Compliance", href: "../assets/readme/lab/sim13_watermark_privacy.html" },
        { label_zh: "Sim-16 音画同步感知器", label_en: "Sim-16 AV Lip-Sync Lab", href: "../assets/readme/lab/sim16_av_lipsync_estop.html" }
      ]
    },
    {
      id: "wz-edge-offline",
      scenes: ["edge_offline"],
      hardware: ["edge_cpu_8g", "single_24g"],
      licenses: ["strict_commercial", "threshold_ok", "research_only"],
      languages: ["zh_en", "en_only", "multilingual"],
      light: "green",
      title_zh: "手机 / 端侧芯片离线语音方案（纯 CPU / NPU / ≤ 8 GB 显存）",
      title_en: "On-Device Mobile & Edge Offline Speech Stack (CPU / NPU / <=8 GB)",
      open_stack_zh: "前端与 VAD：FireRedVAD (0.6M DFSMN, Apache-2.0) / Silero VAD (MIT)；离线 ASR：whisper.cpp / sherpa-onnx (Apache-2.0) + SenseVoice-Small / Parakeet-TDT-0.6B；离线 TTS：Kokoro-82M (Apache-2.0) / KittenTTS 2 (1.6-bit 三值量化, Apache-2.0)；推理引擎：llama.cpp / TensorRT-Edge-LLM / MediaTek NeuroPilot。",
      open_stack_en: "VAD: FireRedVAD (0.6M, Apache-2.0) / Silero (MIT); ASR: whisper.cpp / sherpa-onnx (Apache-2.0) + SenseVoice-Small / Parakeet-TDT; TTS: Kokoro-82M / KittenTTS 2 (1.6-bit ternary, Apache-2.0); Runtime: llama.cpp / TensorRT-Edge-LLM.",
      api_bench_zh: "零网络依赖、零按分钟 API 费用，敏感语音 100% 留存本地（满足医疗/车载/隐私合规）。",
      api_bench_en: "Zero network dependency, $0/min API fee, 100% on-device privacy for automotive/clinical/offline devices.",
      latency_zh: "纯 CPU RTF < 0.25 · 整栈内存 300 MiB – 3.5 GiB · 无网可用",
      latency_en: "CPU RTF < 0.25 · Total RAM 300 MiB - 3.5 GiB · Works 100% offline",
      caveat_zh: "避坑：端侧量化必须保护声码器与梅尔前端在 FP16/FP32，仅对语言模型主体做 W4A16/SmoothQuant 或 1.6-bit 三值量化。",
      caveat_en: "Pitfall: Keep acoustic front-ends and vocoders in FP16/FP32; restrict INT4/SmoothQuant or ternary quantization to LLM weights.",
      links: [
        { chapter_key: "ch_serving", label_zh: "流式部署与端侧量化", label_en: "Serving & Edge", href: "41_streaming-serving-epd-cache-specdecode.html" },
        { chapter_key: "hb_serving", label_zh: "HB-04 推理服务与端侧手册", label_en: "HB-04 Serving & Edge Handbook", href: "research/04_serving_edge_and_voice_agents.html" },
        { label_zh: "Lab 6 异构量化预算台", label_en: "Lab 6 Quantization & VRAM", href: "../assets/readme/lab/lab06_quantization_vram_spatial.html" }
      ]
    }
  ];

  function recommendStacks(filters) {
    var f = filters || {};
    var scene = f.scene || "ALL";
    var hw = f.hardware || "ALL";
    var lic = f.license || "ALL";
    var lang = f.language || "ALL";

    var scored = [];
    for (var i = 0; i < WIZARD_RECIPES.length; i++) {
      var r = WIZARD_RECIPES[i];
      var s = 0;
      if (scene !== "ALL") {
        if (r.scenes.indexOf(scene) !== -1) s += 50;
        else continue;
      }
      if (hw !== "ALL") {
        if (r.hardware.indexOf(hw) !== -1) s += 25;
        else s -= 15;
      }
      if (lic !== "ALL") {
        if (lic === "strict_commercial" && r.light === "green") s += 20;
        else if (r.licenses.indexOf(lic) !== -1) s += 10;
        else s -= 20;
      }
      if (lang !== "ALL") {
        if (r.languages.indexOf(lang) !== -1) s += 15;
        else s -= 10;
      }
      scored.push({ recipe: r, score: s, order: i });
    }
    scored.sort(function (a, b) {
      if (b.score !== a.score) return b.score - a.score;
      return a.order - b.order;
    });
    return scored.map(function (x) { return x.recipe; });
  }

  /* ---------------- Three-Track Cost Calculator Core ---------------- */

  function computeThreeTrackCosts(params, selfHostedCfg) {
    var K = Number(params.turnsK || 10);
    var turnSec = Number(params.turnSec || 30);
    var cachePct = Number(params.cachePct !== undefined ? params.cachePct : 95);
    var videoOn = Boolean(params.videoOn);
    var standbyPct = Number(params.standbyPct !== undefined ? params.standbyPct : 15);
    var monthlyMins = Math.max(1000, Number(params.monthlyMins || 300000));
    var dualHa = params.dualHa !== undefined ? Boolean(params.dualHa) : true;

    var callMins = Math.max(0.5, (K * turnSec) / 60.0);
    var activeFrac = Math.max(0.2, 1.0 - standbyPct / 100.0);
    var standbyFrac = 1.0 - activeFrac;

    var tokPerSec = 32.0;
    var userTokPerTurn = turnSec * 0.45 * tokPerSec;
    var sysTokPerTurn = turnSec * 0.45 * tokPerSec;
    var sysPromptTok = 1000.0;
    var uncachedFactor = 1.0 - (cachePct / 100.0) * 0.90;
    var replayInTok = 0.0;
    var rawReplay = 0.0;
    for (var t = 1; t <= K; t++) {
      var historyTok = sysPromptTok + (t - 1) * (userTokPerTurn + sysTokPerTurn);
      replayInTok += historyTok * uncachedFactor + userTokPerTurn;
      rawReplay += historyTok + userTokPerTurn;
    }
    var totalOutTok = K * sysTokPerTurn;
    var geminiLive1PerMin =
      ((replayInTok / 1e6) * 3.0 + (totalOutTok / 1e6) * 12.0) / callMins +
      (videoOn ? 0.015 : 0.0);
    var geminiLive1NoCache =
      ((rawReplay / 1e6) * 3.0 + (totalOutTok / 1e6) * 12.0) / callMins +
      (videoOn ? 0.015 : 0.0);

    var geminiDuplex1 = activeFrac * (videoOn ? 0.105 : 0.09) + standbyFrac * 0.02;
    var gptLive12 = activeFrac * (videoOn ? 0.07 : 0.05) + standbyFrac * 0.02 + 0.008;
    var metaMuse = activeFrac * 0.02 + standbyFrac * 0.008;
    var xaiGrok = activeFrac * 0.08 + standbyFrac * 0.02;

    var sh = selfHostedCfg || {};
    var fixedBase = Number(sh.mlops_fte_usd_per_month || 15000);
    var haAddon = Number(sh.dual_gpu_ha_fixed_usd_per_month || 3600);
    var skuKey = (params.gpuSku && GPU_SKU_PROFILES[params.gpuSku]) ? params.gpuSku : "default";
    var sku = GPU_SKU_PROFILES[skuKey];
    var peakConcurrency = Number(params.peakConcurrency || 0);
    var utilizationU = Math.max(10, Math.min(95, Number(params.utilizationU || 32)));
    var nodesRequired = 1;
    var fixedMonth = fixedBase + (dualHa ? haAddon : 0);
    var marginal = Number(sh.marginal_compute_transport_usd_per_min || 0.006);
    var effectiveCapMins = monthlyMins;

    if (skuKey !== "default" || peakConcurrency > 0) {
      var capPerNode = sku.maxConcurrencyPerNode || 40;
      var effPeak = peakConcurrency > 0 ? peakConcurrency : Math.ceil(monthlyMins / (43200 * (utilizationU / 100)));
      nodesRequired = Math.max(dualHa ? 2 : 1, Math.ceil(effPeak / capPerNode));
      var nodeRental = skuKey === "default" ? (dualHa ? haAddon : haAddon * 0.5) : (nodesRequired * sku.fixedPerNodeUsd);
      fixedMonth = fixedBase + nodeRental;
      if (skuKey !== "default") marginal = sku.marginalUsdPerMin;
      effectiveCapMins = Math.round(nodesRequired * capPerNode * (utilizationU / 100) * 43200);
    }
    var selfHostPerMin = fixedMonth / monthlyMins + marginal;

    return {
      callMins: callMins,
      fixedMonth: fixedMonth,
      marginal: marginal,
      skuKey: skuKey,
      nodesRequired: nodesRequired,
      utilizationU: utilizationU,
      effectiveCapMins: effectiveCapMins,
      geminiLive1PerMin: geminiLive1PerMin,
      geminiLive1NoCache: geminiLive1NoCache,
      geminiDuplex1: geminiDuplex1,
      gptLive12: gptLive12,
      metaMuse: metaMuse,
      xaiGrok: xaiGrok,
      selfHostPerMin: selfHostPerMin
    };
  }

  function classifySotaRow(row, cols) {
    var blob = "";
    for (var i = 0; i < cols.length; i++) {
      blob += " " + String(row[cols[i]] || "");
    }
    var low = blob.toLowerCase();
    var isClosed = /(closed|proprietary|api|gpt-|gemini|claude|elevenlabs|cartesia|deepgram|assemblyai|rime|inworld|nova-3|lyria|sora|kling|muse|grok|retell|vapi)/i.test(low) &&
      !/(apache|mit|cc-by|bsd|open-weight|open weight)/i.test(low);
    var paramSize = "unknown";
    var pm = low.match(/(\d+(?:\.\d+)?)\s*(m|b)\b/);
    if (pm) {
      var val = parseFloat(pm[1]);
      var unit = pm[2];
      var inB = unit === "m" ? val / 1000.0 : val;
      if (inB <= 3.0) paramSize = "small";
      else if (inB <= 15.0) paramSize = "medium";
      else paramSize = "large";
    }
    return {
      openness: isClosed ? "closed" : "open",
      paramSize: paramSize
    };
  }

  function formatCommercialRate(row, tableType, lang) {
    var isEn = lang === "en";
    if (tableType === "stt") {
      if (typeof row.usd_per_min === "number") return fmtUsd(row.usd_per_min, 4) + "/min";
      if (typeof row.usd_per_min_low === "number" && typeof row.usd_per_min_high === "number") {
        return fmtUsd(row.usd_per_min_low, 4) + " – " + fmtUsd(row.usd_per_min_high, 4) + "/min";
      }
      return "—";
    }
    if (tableType === "tts") {
      var parts = [];
      if (typeof row.usd_per_1m_audio_out === "number") {
        parts.push("$" + row.usd_per_1m_audio_out + "/1M tok" + (row.usd_per_1m_audio_out_2027 ? (" → $" + row.usd_per_1m_audio_out_2027 + " (2027)") : ""));
      }
      if (typeof row.usd_per_1k_chars === "number") {
        parts.push("$" + row.usd_per_1k_chars + "/1k chars");
      } else if (typeof row.usd_per_1k_chars_low === "number") {
        parts.push("$" + row.usd_per_1k_chars_low + "–$" + row.usd_per_1k_chars_high + "/1k chars");
      }
      if (typeof row.usd_per_1k_credits_low === "number") {
        parts.push("$" + row.usd_per_1k_credits_low + "–$" + row.usd_per_1k_credits_high + "/1k credits");
      }
      return parts.join(" · ") || "—";
    }
    if (tableType === "tts_callmin") {
      if (typeof row.est_usd_per_call_min === "number") return fmtUsd(row.est_usd_per_call_min, 4) + "/min";
      if (typeof row.est_usd_per_call_min_low === "number") {
        var base = fmtUsd(row.est_usd_per_call_min_low, 4) + "–" + fmtUsd(row.est_usd_per_call_min_high, 4) + "/min";
        if (typeof row.est_usd_per_call_min_2027_low === "number") {
          base += " (" + (isEn ? "2027: " : "2027 起: ") + fmtUsd(row.est_usd_per_call_min_2027_low, 4) + "–" + fmtUsd(row.est_usd_per_call_min_2027_high, 4) + ")";
        }
        return base;
      }
      return "—";
    }
    if (tableType === "s2s") {
      var segs = [];
      if (typeof row.usd_per_min === "number") segs.push(fmtUsd(row.usd_per_min, 3) + "/min");
      if (typeof row.audio_only_usd_per_min === "number") segs.push((isEn ? "Audio " : "纯音频 ") + fmtUsd(row.audio_only_usd_per_min, 3) + "/min");
      if (typeof row.audio_video_usd_per_min === "number") segs.push((isEn ? "AV " : "音视频 ") + fmtUsd(row.audio_video_usd_per_min, 3) + "/min");
      if (typeof row.standby_usd_per_min === "number") segs.push((isEn ? "Standby " : "待机 ") + fmtUsd(row.standby_usd_per_min, 3) + "/min");
      if (typeof row.approx_usd_per_min === "number") segs.push("~" + fmtUsd(row.approx_usd_per_min, 3) + "/min");
      if (typeof row.audio_in_usd_per_1m === "number" || typeof row.audio_out_usd_per_1m === "number") {
        segs.push("In $" + (row.audio_in_usd_per_1m || "?") + " / Out $" + (row.audio_out_usd_per_1m || "?") + " per 1M tok");
      }
      if (typeof row.video_1fps_usd_per_min === "number") segs.push("1 FPS " + fmtUsd(row.video_1fps_usd_per_min, 3) + "/min");
      if (row.implicit_cache_discount_pct) segs.push(row.implicit_cache_discount_pct + "% " + (isEn ? "cache" : "隐式缓存"));
      return segs.join(" · ") || "—";
    }
    return "—";
  }

  function filterRegulations(items, query, statusFilter) {
    var list = Array.isArray(items) ? items : [];
    var q = norm(query);
    var st = statusFilter || "ALL";
    var out = [];
    for (var i = 0; i < list.length; i++) {
      var r = list[i];
      if (st !== "ALL" && r.status !== st) continue;
      if (q) {
        var blob = norm(
          [
            r.id, r.status, r.jurisdiction_zh, r.jurisdiction_en,
            r.statute_zh, r.statute_en, r.effective_zh, r.effective_en,
            r.scope_zh, r.scope_en, r.action_zh, r.action_en, r.chapter_ref
          ].join(" ")
        );
        if (blob.indexOf(q) === -1) continue;
      }
      out.push(r);
    }
    return out;
  }

  function filterExtendedCatalog(items, query, chapterFilter) {
    var list = Array.isArray(items) ? items : [];
    var q = norm(query);
    var ch = chapterFilter || "ALL";
    var out = [];
    for (var i = 0; i < list.length; i++) {
      var it = list[i];
      if (ch !== "ALL") {
        var chStr = String(it.chapter || "");
        if (chStr.indexOf(ch) === -1) continue;
      }
      if (q) {
        var blob = norm(
          [
            it.id, it.name, it.chapter,
            it.category_zh, it.category_en,
            it.source_zh, it.source_en,
            it.license_zh, it.license_en,
            it.summary_zh, it.summary_en
          ].join(" ")
        );
        if (blob.indexOf(q) === -1) continue;
      }
      out.push(it);
    }
    return out;
  }

  if (typeof module !== "undefined" && module && module.exports) {
    module.exports = {
      escHtml: escHtml,
      isSafeHref: isSafeHref,
      resolveTabAlias: resolveTabAlias,
      resolveDynamicLinkHref: resolveDynamicLinkHref,
      recommendStacks: recommendStacks,
      computeThreeTrackCosts: computeThreeTrackCosts,
      classifySotaRow: classifySotaRow,
      formatCommercialRate: formatCommercialRate,
      filterRegulations: filterRegulations,
      filterExtendedCatalog: filterExtendedCatalog,
      filterDatasetsBenchmarks: filterDatasetsBenchmarks,
      extractDatasetsItems: extractDatasetsItems,
      normalizeDatasetTrackId: normalizeDatasetTrackId,
      DATASET_TRACK_LABELS: DATASET_TRACK_LABELS,
      CHAPTER_LINK_ALIASES: CHAPTER_LINK_ALIASES,
      GPU_SKU_PROFILES: GPU_SKU_PROFILES,
      WIZARD_RECIPES: WIZARD_RECIPES
    };
  }

  /* ---------------- Browser Controller ---------------- */

  var doc = root && root.document;
  if (!doc || typeof doc.getElementById !== "function") return;

  var data = root.OMNI_ECOSYSTEM_DATA;
  var appEl = doc.getElementById("ecosystem-app");
  if (!data || !appEl) return;

  function detectLang() {
    var attr = (appEl.getAttribute("data-lang") || "").toLowerCase().trim();
    if (attr === "en" || attr === "zh") return attr;
    if (data.lang === "en" || data.lang === "zh") return data.lang;
    var htmlLang = ((doc.documentElement && doc.documentElement.getAttribute("lang")) || "").toLowerCase();
    if (htmlLang.indexOf("en") === 0) return "en";
    return "zh";
  }

  var LANG = detectLang();
  var IS_EN = LANG === "en";
  var ASSET_PREFIX = (doc.documentElement && doc.documentElement.hasAttribute("data-asset-prefix"))
    ? (doc.documentElement.dataset.assetPrefix || "")
    : "";
  var REPO_META = doc.querySelector('meta[name="omni-repo-root"]');
  var REPO_PREFIX = (REPO_META && REPO_META.getAttribute("content")) || (ASSET_PREFIX + "../");

  var HAS_OPS_PANEL = Boolean(doc.querySelector('section[data-eco-panel="tab-ops"]'));
  var SIXTH_TAB_ID = HAS_OPS_PANEL ? "tab-ops" : "tab-repos";
  var REPO_COUNT = (data.counts && typeof data.counts.repos === "number")
    ? data.counts.repos
    : (Array.isArray(data.repos) && data.repos.length ? data.repos.length : 278);
  var DS_RAW_ITEMS = extractDatasetsItems(data.datasets_benchmarks);
  var DS_ITEMS = filterDatasetsBenchmarks(DS_RAW_ITEMS, { type: "ALL", track: "ALL", license: "ALL", query: "" });
  var DS_CORPORA_COUNT = 0;
  var DS_BENCHMARKS_COUNT = 0;
  for (var dci = 0; dci < DS_ITEMS.length; dci++) {
    var dck = norm(DS_ITEMS[dci].type || DS_ITEMS[dci].kind || (String(DS_ITEMS[dci].id || "").toUpperCase().indexOf("B") === 0 ? "benchmark" : "corpus"));
    if (dck === "benchmark") DS_BENCHMARKS_COUNT++;
    else DS_CORPORA_COUNT++;
  }
  var HAS_DATASETS_TAB = DS_ITEMS.length > 0;

  var TABS_META = [
    { id: "tab-wizard", zh: "1. 🧭 场景选型向导", en: "1. 🧭 Scenario Wizard" },
    { id: "tab-pricing", zh: "2. 💰 商业价目与三轨计算器", en: "2. 💰 Pricing & 3-Track Calc" },
    { id: "tab-sota", zh: "3. 🏆 七大赛道 SOTA 榜单", en: "3. 🏆 7 SOTA Leaderboards" },
    { id: "tab-license", zh: "4. 🚦 四层许可红绿灯", en: "4. 🚦 4-Layer License Audit" },
    { id: "tab-metrics", zh: "5. 📏 评测指标体感尺", en: "5. 📏 Metric Rulers" },
    { id: SIXTH_TAB_ID, zh: "6. 🕒 停服倒计时·日志·" + REPO_COUNT + " 开源仓", en: "6. 🕒 Sunsets, Changelog & " + REPO_COUNT + " Repos" }
  ];
  if (HAS_DATASETS_TAB) {
    TABS_META.splice(3, 0, {
      id: "tab-datasets",
      zh: "3b. 语料与基准秒搜 (" + DS_ITEMS.length + ")",
      en: "3b. Datasets & Benchmarks (" + DS_ITEMS.length + ")"
    });
  }

  var I18N = {
    zh: {
      wizardIntro: "按「目标场景 × 硬件预算 × 商用许可 × 语言」四维筛选，实时匹配开源组合、商业 API 对标、延迟预期与教程章节/实验室入口。",
      sceneLabel: "目标场景",
      hwLabel: "硬件预算",
      licLabel: "商用许可",
      langLabel: "语言需求",
      scenes: [
        ["ALL", "全部场景"],
        ["voice_agent", "全双工 Voice Agent / 实时客服"],
        ["asr", "高精度 ASR 转写 / 中英混说"],
        ["tts", "零样本语音合成 / 流式 TTS"],
        ["omni", "全模态音视频理解与推理"],
        ["music_av", "音乐 / 音效 / 音视频联合生成"],
        ["edge_offline", "手机与端侧离线低显存部署"]
      ],
      hardwares: [
        ["ALL", "全部硬件预算"],
        ["api_only", "零 GPU（纯商业 API）"],
        ["edge_cpu_8g", "端侧 CPU / 手机 / ≤ 8 GB 显存"],
        ["single_24g", "单卡 24 GB（RTX 4090 / L4）"],
        ["datacenter_80g", "数据中心 80 GB+（A100 / H100）"]
      ],
      licenses: [
        ["ALL", "全部许可要求"],
        ["strict_commercial", "严格可商用（绿灯 Apache/MIT）"],
        ["threshold_ok", "接受营收/社区条款（绿灯+黄灯）"],
        ["research_only", "学术/研究不限"]
      ],
      languages: [
        ["ALL", "全部语言"],
        ["zh_en", "中文 + 中英混说优先"],
        ["en_only", "纯英文优先"],
        ["multilingual", "多语种（30+ 语）"]
      ],
      openStackTag: "推荐开源组合",
      apiBenchTag: "商业 API 对标",
      latencyTag: "硬件与延迟预期",
      caveatTag: "避坑红线",
      jumpCalc: "去三轨计算器核算成本 →",
      jumpLic: "去四层许可体检 →",
      jumpRepos: "去 " + REPO_COUNT + " 开源仓查 SHA →",
      wizardCount: function (n) { return "已匹配 " + n + " 套落地方案（按契合度排序）"; },
      calcTitle: "三轨实时成本计算器",
      calcIntro: "拖动滑块调整对话轮次 K、隐式缓存命中率、1 FPS 视频与月通话规模，实时对比轨道 A（Token+缓存）、轨道 B（按秒全双工）与轨道 C（自建双卡 HA 盈亏线 M*）。",
      turns: "对话轮次 K",
      turnSec: "单轮时长",
      cache: "隐式缓存命中率（gemini-live-1）",
      standby: "静默/待机占比",
      monthly: "月总通话分钟数",
      peakConcurrency: "峰值并发路数 C_peak",
      utilizationU: "昼夜潮汐平均利用率 u",
      gpuSkuLabel: "自建 GPU SKU 选型",
      tcoCapSummary: function (nodes, capMins, u, note) {
        return "需 " + nodes + " 节点 · 在 " + u + "% 潮汐利用率下月理论承载 ~" + Math.round(capMins / 10000) + " 万分钟 · " + note;
      },
      dsTitle: "语料与评测基准秒搜",
      dsSubtitle: function (total, corp, bench, tombs) {
        return "共收录 " + total + " 项活跃条目（" + corp + " 语料 + " + bench + " 基准" + (tombs > 0 ? "；另含 " + tombs + " 项撤稿墓碑 B46 不计入活跃总数" : "") + "），支持按 ID / 名称 / 任务 / 语种 / 许可 / CLI 题号毫秒级检索。";
      },
      dsSearchPh: "秒搜 ID、名称、任务、语种、许可、arXiv 或 CLI 题号（如 D01 / B01 / YODAS / MMAU / CC0 / Q-01 / B46）…",
      dsTypes: [["ALL", "全部 (" + DS_ITEMS.length + ")"], ["corpus", "语料 (" + DS_CORPORA_COUNT + ")"], ["benchmark", "基准 (" + DS_BENCHMARKS_COUNT + ")"]],
      dsAllTracks: "全部赛道（Track 1–7）",
      dsLicenses: [["ALL", "全部许可"], ["green", "绿灯 · 商用友好"], ["yellow", "黄灯 · 需核查条款"], ["red", "红灯 · 仅限非商/门控"]],
      dsCols: ["编号", "类型", "名称与定位", "任务 / 语种 / arXiv", "赛道 (Track 1–7)", "许可红绿灯", "出处"],
      dsStatus: function (shown, total, corpShown, benchShown) {
        return "命中 " + shown + " / " + total + " 项活跃条目（语料 " + corpShown + " · 基准 " + benchShown + "）";
      },
      dsEmptyHint: "未命中匹配条目，请尝试放宽关键词或重置类型/赛道/许可筛选。",
      dsResetBtn: "重置筛选",
      dsB46Tombstone: "提示：原编号 B46（Real-Time Audio Tool Bench）因 ICLR 2027 撤回投稿已标记为墓碑槽位，不计入 269 项活跃总数（144 语料 + 125 基准）。",
      videoToggle: "开启实时 1 FPS 视频 / 屏幕共享",
      haToggle: "自建计入双卡 HA 冗余（+$3,600/月）",
      beHeading: "自建双卡 HA 盈亏平衡线（月通话分钟数 M*）",
      beCols: ["对比商业 API", "当前单分钟估算", "自建回本门槛 M* 与结论"],
      pricingTablesTitle: "商业 API 全量价目与选型对照表（单源自 reports/snapshots/2026-12.json）",
      pricingFilterPh: "过滤全部 4 张商业价目表（如 Deepgram / Mistral / Gemini / Meta / OpenAI / LiveKit / Vapi）…",
      refWorkloadPrefix: "参考工作负载统一口径：",
      tblSttTitle: "表 1 · 流式 STT 语音识别商业价目表",
      tblTtsTitle: "表 2 · 流式 TTS 语音合成商业价目表（含 2027 调价预警）",
      tblS2sTitle: "表 3 · 原生全双工 S2S API 全量价目表",
      tblOrchTitle: "表 4 · 语音编排平台费用与端到端架构每分钟成本对照",
      sotaOpenFilter: [["ALL", "全部开放性"], ["open", "开源权重/开放模型"], ["closed", "闭源商业 API"]],
      sotaParamFilter: [["ALL", "全部参数规模"], ["small", "轻量 ≤ 3B"], ["medium", "中等 3B–15B"], ["large", "大规模 > 15B"]],
      licLights: { ALL: "全部红绿灯", red: "红灯 · 禁商/强传染", yellow: "黄灯 · 门槛/条款约束", green: "绿灯 · 商用友好" },
      licLayers: ["ALL", "代码层", "权重层", "数据层", "依赖层"],
      licAllLayers: "全部四层",
      licStatus: function (s, t, r, y, g) { return "展示 " + s + " / " + t + " 条（总计：红灯 " + r + " · 黄灯 " + y + " · 绿灯 " + g + "）"; },
      regTitle: "全球音频 AI 合规与标识法规排期速查（承接 Ch27–28 · HB-06 §3.4）",
      regIntro: "同步正文第 27–28 章安全护栏与合规门禁及 Sim-13 校验核，按法域汇总已生效法规与待决联邦法案进度（工程合规参考，非正式法律意见）。",
      regFilterPh: "过滤法域或法规（如 EU AI Act / GB 45438 / TCPA / SB 1000 / BIPA / ELVIS / NO FAKES）…",
      regStatuses: { ALL: "全部状态", in_force: "已生效", enacted: "已签署/已生效", pending: "立法审议中" },
      regCols: ["编号", "状态", "法域与法规条款", "生效时间与进程", "核心音频 AI 义务", "工程落地动作"],
      regStatusText: function (s, t) { return "展示 " + s + " / " + t + " 项跨法域法规排期条目"; },
      extTitle: "全书扩展模型、框架与专题基准对照索引（HB-06 §2.3 · 不计入 " + REPO_COUNT + " 锁定仓）",
      extIntro: "收录正文第 1–37 章提及但未全部纳入 " + REPO_COUNT + " 仓锁表的长尾模型、框架与专题基准，支持按名称、章节或 arXiv 快速检索。",
      extFilterPh: "检索扩展模型、框架或基准（如 AudioLM / VoxServe / DolphinGemma / DIFFA-2 / VoiceGuard）…",
      extAllChapters: "全部章节 (Ch01–Ch37)",
      extCols: ["编号", "名称", "归属章节", "定位与类别", "核验来源 / arXiv", "许可与合规边界", "简要说明"],
      extStatusText: function (s, t) { return "扩展模型索引命中 " + s + " / " + t + " 项（独立于上方 " + REPO_COUNT + " 锁定开源仓）"; },
      repoExtHint: function (n) { return " · 下方扩展模型索引另命中 " + n + " 项"; },
      lifeTitle: "商业 API 停服倒计时与生命周期台账",
      changelogTitle: "版本更新日志与勘误时间线（Changelog & Errata）",
      changelogFilterPh: "搜索勘误/更新日志（如 " + REPO_COUNT + " / Lab-03 / 音频 / PDF / 归一化）…",
      reposTitle: REPO_COUNT + " 上游锁定开源仓索引",
      toggleShaShow: "展开锁定 SHA 与核验日期",
      toggleShaHide: "收起锁定 SHA 列",
      allCats: "全部 9 大领域",
      allTiers: "全部许可梯队",
      repoStatus: function (h, t, cut) { return "命中 " + h + " / " + t + " 个上游锁定仓库（信息截止 " + cut + "）"; },
      gotoChapter: "查看对应章节 →",
      redlinePrefix: "评测红线："
    },
    en: {
      wizardIntro: "Filter across Scenario × Hardware Budget × Commercial License × Language to get matched open-source stacks, commercial API benchmarks, latency budgets, and chapter/lab links.",
      sceneLabel: "Target Scenario",
      hwLabel: "Hardware Budget",
      licLabel: "Commercial License",
      langLabel: "Language Scope",
      scenes: [
        ["ALL", "All Scenarios"],
        ["voice_agent", "Full-Duplex Voice Agent / Support"],
        ["asr", "High-Accuracy Streaming ASR"],
        ["tts", "Zero-Shot & Streaming TTS"],
        ["omni", "Omni-Modal AV Understanding"],
        ["music_av", "Music, Foley SFX & AV Generation"],
        ["edge_offline", "Mobile / On-Device Offline Stack"]
      ],
      hardwares: [
        ["ALL", "Any Hardware Budget"],
        ["api_only", "Zero GPU (Commercial API Only)"],
        ["edge_cpu_8g", "Edge CPU / Mobile / <= 8 GB VRAM"],
        ["single_24g", "Single 24 GB GPU (RTX 4090 / L4)"],
        ["datacenter_80g", "Datacenter 80 GB+ (A100 / H100)"]
      ],
      licenses: [
        ["ALL", "Any License"],
        ["strict_commercial", "Strict Commercial (Green Apache/MIT)"],
        ["threshold_ok", "Threshold / Community OK (Green+Yellow)"],
        ["research_only", "Academic / Research OK"]
      ],
      languages: [
        ["ALL", "All Languages"],
        ["zh_en", "Mandarin + ZH/EN Code-Switching"],
        ["en_only", "English Primary"],
        ["multilingual", "Multilingual (30+ languages)"]
      ],
      openStackTag: "Recommended Open Stack",
      apiBenchTag: "Commercial API Benchmark",
      latencyTag: "Hardware & Latency Target",
      caveatTag: "Key Engineering Pitfall",
      jumpCalc: "Estimate cost in 3-Track Calc →",
      jumpLic: "Audit 4-Layer License →",
      jumpRepos: "Inspect " + REPO_COUNT + " Pinned Repos →",
      wizardCount: function (n) { return "Matched " + n + " production recipes (ranked by fit)"; },
      calcTitle: "Three-Track Live Voice Cost Calculator",
      calcIntro: "Drag sliders for dialogue turns K, implicit cache hit rate, 1 FPS video, and monthly volume to compare Track A (token+cache), Track B (per-second full-duplex), and Track C (dual-GPU HA breakeven M*).",
      turns: "Dialogue turns K",
      turnSec: "Seconds per turn",
      cache: "Implicit cache hit rate (gemini-live-1)",
      standby: "Silence / standby share",
      monthly: "Monthly call minutes",
      peakConcurrency: "Peak concurrency C_peak",
      utilizationU: "Diurnal utilization u",
      gpuSkuLabel: "Self-Hosted GPU SKU",
      tcoCapSummary: function (nodes, capMins, u, note) {
        return nodes + " node(s) · ~" + Math.round(capMins / 1000) + "k min/mo capacity at " + u + "% utilization · " + note;
      },
      dsTitle: "Datasets & Benchmarks Instant Search",
      dsSubtitle: function (total, corp, bench, tombs) {
        return "Indexed " + total + " active entries (" + corp + " corpora + " + bench + " benchmarks" + (tombs > 0 ? "; " + tombs + " tombstoned slot B46 excluded from active count" : "") + "). Instant client-side search by ID, name, task, language, license, or CLI recipe ID.";
      },
      dsSearchPh: "Instant search ID, name, task, language, license, arXiv, or CLI recipe (e.g., D01, B01, YODAS, MMAU, CC0, Q-01, B46)...",
      dsTypes: [["ALL", "All (" + DS_ITEMS.length + ")"], ["corpus", "Corpora (" + DS_CORPORA_COUNT + ")"], ["benchmark", "Benchmarks (" + DS_BENCHMARKS_COUNT + ")"]],
      dsAllTracks: "All Tracks (Track 1-7)",
      dsLicenses: [["ALL", "All Licenses"], ["green", "Green · Commercial"], ["yellow", "Yellow · Check Clause"], ["red", "Red · Non-Commercial / Gated"]],
      dsCols: ["ID", "Type", "Name & Summary", "Task / Languages / arXiv", "Track (1-7)", "License Light", "Reference"],
      dsStatus: function (shown, total, corpShown, benchShown) {
        return "Matched " + shown + " / " + total + " active entries (" + corpShown + " corpora · " + benchShown + " benchmarks)";
      },
      dsEmptyHint: "No matching datasets or benchmarks. Try clearing keywords or resetting filters.",
      dsResetBtn: "Reset Filters",
      dsB46Tombstone: "Notice: Legacy slot B46 (Real-Time Audio Tool Bench) is permanently tombstoned (withdrawn ICLR 2027 submission) and excluded from the 269 active entries (144 corpora + 125 benchmarks).",
      videoToggle: "Enable live 1 FPS video / screen share",
      haToggle: "Include dual-GPU HA floor (+$3,600/mo)",
      beHeading: "Self-Hosted Dual-GPU HA Breakeven (Monthly Minutes M*)",
      beCols: ["Commercial API Baseline", "Estimated $/min", "Breakeven M* & Verdict"],
      pricingTablesTitle: "Complete Commercial Pricing & Stack Comparison Tables (SSOT: reports/snapshots/2026-12.json)",
      pricingFilterPh: "Filter all 4 pricing tables (e.g., Deepgram, Mistral, Gemini, Meta, OpenAI, LiveKit, Vapi)...",
      refWorkloadPrefix: "Reference workload baseline: ",
      tblSttTitle: "Table 1 · Streaming STT Commercial Rates",
      tblTtsTitle: "Table 2 · Streaming TTS Commercial Rates (incl. 2027 repricing alerts)",
      tblS2sTitle: "Table 3 · Native Full-Duplex S2S API Rates",
      tblOrchTitle: "Table 4 · Orchestration Platforms & End-to-End Stack Cost per Minute",
      sotaOpenFilter: [["ALL", "All Models"], ["open", "Open Weights / Research"], ["closed", "Closed Commercial API"]],
      sotaParamFilter: [["ALL", "All Parameter Sizes"], ["small", "Compact <= 3B"], ["medium", "Mid 3B-15B"], ["large", "Large > 15B"]],
      licLights: { ALL: "All Traffic Lights", red: "Red · No Commercial / Copyleft", yellow: "Yellow · Threshold / Clauses", green: "Green · Commercial Ready" },
      licLayers: ["ALL", "Code", "Weights", "Data", "Dependencies"],
      licAllLayers: "All 4 Layers",
      licStatus: function (s, t, r, y, g) { return "Showing " + s + " / " + t + " rules (Total: Red " + r + " · Yellow " + y + " · Green " + g + ")"; },
      regTitle: "Global Audio AI Compliance & Labeling Regulatory Timeline (Ch27-28 · HB-06 §3.4)",
      regIntro: "Synced with Chapters 27-28 safety guardrails, release gates, and Sim-13, tracking enacted statutes and pending federal bills across jurisdictions (engineering guidance, not formal legal advice).",
      regFilterPh: "Filter jurisdiction or statute (e.g., EU AI Act, GB 45438, TCPA, SB 1000, BIPA, ELVIS, NO FAKES)...",
      regStatuses: { ALL: "All Statuses", in_force: "In Force", enacted: "Enacted / In Force", pending: "Pending Bill" },
      regCols: ["ID", "Status", "Jurisdiction & Statute", "Effective Dates / Track", "Core Audio AI Obligations", "Engineering Action"],
      regStatusText: function (s, t) { return "Showing " + s + " / " + t + " cross-jurisdiction regulatory entries"; },
      extTitle: "Extended Book-Wide Model, Framework & Benchmark Index (HB-06 §2.3 · Separate from " + REPO_COUNT + " Pinned Repos)",
      extIntro: "Covers long-tail models, frameworks, and benchmarks referenced across Chapters 1-37 outside the " + REPO_COUNT + " pinned repositories, searchable by name, chapter, or arXiv ID.",
      extFilterPh: "Search extended models, frameworks, or benchmarks (e.g., AudioLM, VoxServe, DolphinGemma, DIFFA-2)...",
      extAllChapters: "All Chapters (Ch01-Ch37)",
      extCols: ["ID", "Name", "Chapter", "Category & Role", "Verified Source / arXiv", "License & Compliance Boundary", "Summary"],
      extStatusText: function (s, t) { return "Matched " + s + " / " + t + " extended catalog entries (separate from " + REPO_COUNT + " pinned repos)"; },
      repoExtHint: function (n) { return " · " + n + " additional hit(s) in Extended Model Index below"; },
      lifeTitle: "Commercial API Sunset Countdown & Lifecycle Ledger",
      changelogTitle: "Edition Changelog & Errata Timeline",
      changelogFilterPh: "Filter changelog & errata (e.g., " + REPO_COUNT + ", Lab-03, audio, PDF, normalizer)...",
      reposTitle: REPO_COUNT + " Pinned Upstream Open-Source Repositories",
      toggleShaShow: "Show Pinned SHA & Verified Date",
      toggleShaHide: "Hide Pinned SHA Column",
      allCats: "All 9 Domains",
      allTiers: "All License Tiers",
      repoStatus: function (h, t, cut) { return "Matched " + h + " / " + t + " pinned repositories (cutoff " + cut + ")"; },
      gotoChapter: "Open chapter →",
      redlinePrefix: "Evaluation Redline: "
    }
  };

  var L = I18N[LANG] || I18N.zh;

  function clear(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  function injectStyles() {
    if (doc.getElementById("omni-eco-v2-style")) return;
    var st = doc.createElement("style");
    st.id = "omni-eco-v2-style";
    st.textContent = [
      ".eco-wizard-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;margin:12px 0;}",
      ".eco-wizard-field{display:flex;flex-direction:column;gap:4px;font-size:.82rem;font-weight:600;}",
      ".eco-recipe-list{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:14px;margin-top:12px;}",
      ".eco-recipe-card{padding:14px 16px;border-radius:12px;border:1px solid var(--line,#dbe3ee);background:var(--bg-panel,#fff);display:flex;flex-direction:column;gap:8px;}",
      "[data-theme='dark'] .eco-recipe-card{background:var(--bg-panel,#171d25);border-color:var(--line,#2a333e);}",
      ".eco-recipe-head{display:flex;align-items:flex-start;justify-content:space-between;gap:8px;}",
      ".eco-recipe-title{margin:0;font-size:1.02rem;line-height:1.35;}",
      ".eco-recipe-row{font-size:.86rem;line-height:1.5;}",
      ".eco-recipe-links{display:flex;flex-wrap:wrap;gap:6px;margin-top:4px;padding-top:8px;border-top:1px dashed var(--line,#dbe3ee);}",
      ".eco-mini-btn{display:inline-flex;align-items:center;padding:4px 10px;border-radius:999px;font-size:.78rem;font-weight:600;text-decoration:none;border:1px solid var(--line,#cbd5e1);background:var(--bg-soft,#f8fafc);color:var(--cobalt,#1c4a86);cursor:pointer;}",
      ".eco-mini-btn:hover{border-color:var(--cobalt,#1c4a86);background:rgba(28,74,134,.08);}",
      "[data-theme='dark'] .eco-mini-btn{background:#1c242e;border-color:#334155;color:#8fc0f9;}",
      ".eco-subsec-title{margin:20px 0 8px;font-size:1.08rem;}",
      ".eco-workload-bar{padding:8px 12px;border-radius:8px;font-size:.83rem;background:rgba(28,74,134,.07);border:1px solid rgba(28,74,134,.18);margin:8px 0 12px;}",
      "[data-theme='dark'] .eco-workload-bar{background:rgba(121,174,242,.10);border-color:rgba(121,174,242,.26);}",
      ".eco-errata-details{border:1px solid var(--line,#dbe3ee);border-radius:10px;padding:10px 14px;margin-bottom:10px;background:var(--bg-panel,#fff);}",
      "[data-theme='dark'] .eco-errata-details{background:#171d25;border-color:#2a333e;}",
      ".eco-errata-details summary{cursor:pointer;font-weight:700;font-size:.94rem;}",
      ".eco-sha-hidden th[data-sha-col],.eco-sha-hidden td[data-sha-col]{display:none;}",
      ".ds-intro{margin:0 0 10px;font-size:.88rem;color:var(--muted,#5A554D);}",
      ".ds-type-pills{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 8px;align-items:center;}",
      ".ds-recipe-badge{display:inline-block;margin:3px 4px 0 0;padding:1px 6px;border-radius:4px;font-size:.72rem;font-weight:600;background:rgba(28,74,134,.10);color:var(--cobalt,#1c4a86);font-family:var(--font-mono,ui-monospace,monospace);}",
      "[data-theme='dark'] .ds-recipe-badge{background:rgba(121,174,242,.18);color:#8fc0f9;}",
      "#tab-datasets .table-wrap{max-width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;}",
      "#tab-datasets .eco-table{min-width:680px;width:100%;}",
      "#tab-datasets .eco-table td{overflow-wrap:anywhere;word-break:break-word;vertical-align:top;}",
      "@media (max-width:640px){#tab-datasets .wb-toolbar{flex-direction:column;align-items:stretch;}#tab-datasets .wb-select,#tab-datasets .wb-search{width:100%;max-width:100%;}}"
    ].join("\n");
    (doc.head || doc.documentElement).appendChild(st);
  }
  injectStyles();

  /* ---------------- Build / Upgrade 6-Tab Shell Safely ---------------- */

  function ensureSixTabShell() {
    var existingTabsBar = appEl.querySelector(".wb-tabs");
    var hasWizard = Boolean(doc.getElementById("tab-wizard"));
    var hero = appEl.querySelector(".wb-hero");

    /* Always normalize tab bar order & 6-tab buttons so decision priority holds across v1 & v2 HTML */
    var tabsBar = existingTabsBar;
    if (!tabsBar) {
      tabsBar = doc.createElement("div");
      tabsBar.className = "wb-tabs";
      tabsBar.setAttribute("role", "tablist");
      if (hero && hero.nextSibling) appEl.insertBefore(tabsBar, hero.nextSibling);
      else appEl.appendChild(tabsBar);
    }
    clear(tabsBar);
    for (var i = 0; i < TABS_META.length; i++) {
      var tm = TABS_META[i];
      var btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "wb-tab" + (i === 0 ? " is-active" : "");
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", i === 0 ? "true" : "false");
      btn.setAttribute("data-eco-tab", tm.id);
      btn.textContent = IS_EN ? tm.en : tm.zh;
      tabsBar.appendChild(btn);
    }

    /* Ensure Tab 1: Scenario Wizard panel exists */
    if (!hasWizard) {
      var wizSec = doc.createElement("section");
      wizSec.id = "tab-wizard";
      wizSec.className = "eco-panel";
      wizSec.setAttribute("data-eco-panel", "tab-wizard");
      wizSec.setAttribute("aria-label", IS_EN ? "Scenario Selection Wizard" : "场景选型向导");
      tabsBar.parentNode.insertBefore(wizSec, tabsBar.nextSibling);
    }

    /* Ensure all required panels exist */
    var requiredPanels = ["tab-wizard", "tab-pricing", "tab-sota", "tab-license", "tab-metrics", SIXTH_TAB_ID];
    if (HAS_DATASETS_TAB) requiredPanels.splice(3, 0, "tab-datasets");
    for (var p = 0; p < requiredPanels.length; p++) {
      var pid = requiredPanels[p];
      if (!doc.querySelector('[data-eco-panel="' + pid + '"]')) {
        var sec = doc.createElement("section");
        sec.id = pid;
        sec.className = "eco-panel";
        sec.setAttribute("data-eco-panel", pid);
        sec.hidden = pid !== "tab-wizard";
        appEl.appendChild(sec);
      }
    }
  }
  ensureSixTabShell();

  var tabButtons = Array.prototype.slice.call(appEl.querySelectorAll("[data-eco-tab]"));
  var tabPanels = Array.prototype.slice.call(appEl.querySelectorAll("[data-eco-panel]"));

  function activateTab(tabId, updateHash) {
    var resolved = resolveTabAlias(tabId, HAS_OPS_PANEL) || "tab-wizard";
    var matched = false;
    for (var i = 0; i < tabButtons.length; i++) {
      var id = tabButtons[i].getAttribute("data-eco-tab");
      var active = id === resolved;
      if (active) matched = true;
      tabButtons[i].classList.toggle("is-active", active);
      tabButtons[i].setAttribute("aria-selected", active ? "true" : "false");
    }
    if (!matched && tabButtons.length) {
      resolved = tabButtons[0].getAttribute("data-eco-tab");
      tabButtons[0].classList.add("is-active");
      tabButtons[0].setAttribute("aria-selected", "true");
    }
    for (var p = 0; p < tabPanels.length; p++) {
      var pid = tabPanels[p].getAttribute("data-eco-panel");
      tabPanels[p].hidden = pid !== resolved;
    }
    if (updateHash && root.history && root.history.replaceState) {
      try { root.history.replaceState(null, "", "#" + resolved); } catch (_e) {}
    }
  }

  for (var tb = 0; tb < tabButtons.length; tb++) {
    (function (btn) {
      btn.addEventListener("click", function () {
        activateTab(btn.getAttribute("data-eco-tab"), true);
      });
    })(tabButtons[tb]);
  }

  /* ---------------- Tab 1: Scenario Selection Wizard ---------------- */

  function mountWizardTab() {
    var panel = doc.getElementById("tab-wizard");
    if (!panel) return;
    clear(panel);

    var intro = doc.createElement("p");
    intro.textContent = L.wizardIntro;
    panel.appendChild(intro);

    var grid = doc.createElement("div");
    grid.className = "eco-wizard-grid";

    function makeSelect(id, labelText, options) {
      var wrap = doc.createElement("label");
      wrap.className = "eco-wizard-field";
      var sp = doc.createElement("span");
      sp.textContent = labelText;
      var sel = doc.createElement("select");
      sel.id = id;
      sel.className = "wb-select";
      for (var i = 0; i < options.length; i++) {
        var opt = doc.createElement("option");
        opt.value = options[i][0];
        opt.textContent = options[i][1];
        sel.appendChild(opt);
      }
      wrap.appendChild(sp);
      wrap.appendChild(sel);
      grid.appendChild(wrap);
      return sel;
    }

    var selScene = makeSelect("wiz-scene", L.sceneLabel, L.scenes);
    var selHw = makeSelect("wiz-hw", L.hwLabel, L.hardwares);
    var selLic = makeSelect("wiz-lic", L.licLabel, L.licenses);
    var selLang = makeSelect("wiz-lang", L.langLabel, L.languages);
    panel.appendChild(grid);

    var statusEl = doc.createElement("div");
    statusEl.id = "wiz-status";
    statusEl.className = "wb-status";
    statusEl.setAttribute("aria-live", "polite");
    panel.appendChild(statusEl);

    var listEl = doc.createElement("div");
    listEl.id = "wiz-results";
    listEl.className = "eco-recipe-list";
    panel.appendChild(listEl);

    function renderWizard() {
      clear(listEl);
      var recs = recommendStacks({
        scene: selScene.value,
        hardware: selHw.value,
        license: selLic.value,
        language: selLang.value
      });
      statusEl.textContent = L.wizardCount(recs.length);

      for (var i = 0; i < recs.length; i++) {
        var r = recs[i];
        var card = doc.createElement("article");
        card.className = "eco-recipe-card";

        var head = doc.createElement("div");
        head.className = "eco-recipe-head";
        var h3 = doc.createElement("h3");
        h3.className = "eco-recipe-title";
        h3.textContent = IS_EN ? r.title_en : r.title_zh;
        var pill = doc.createElement("span");
        pill.className = "eco-pill eco-pill--" + (r.light === "green" ? "green" : "yellow");
        pill.textContent = r.light === "green"
          ? (IS_EN ? "Commercial Green" : "商用绿灯")
          : (IS_EN ? "Verify Clause" : "需核查条款");
        head.appendChild(h3);
        head.appendChild(pill);
        card.appendChild(head);

        var rows = [
          [L.openStackTag, IS_EN ? r.open_stack_en : r.open_stack_zh],
          [L.apiBenchTag, IS_EN ? r.api_bench_en : r.api_bench_zh],
          [L.latencyTag, IS_EN ? r.latency_en : r.latency_zh],
          [L.caveatTag, IS_EN ? r.caveat_en : r.caveat_zh]
        ];
        for (var k = 0; k < rows.length; k++) {
          var div = doc.createElement("div");
          div.className = "eco-recipe-row";
          var st = doc.createElement("strong");
          st.textContent = rows[k][0] + "：";
          if (IS_EN) st.textContent = rows[k][0] + ": ";
          div.appendChild(st);
          div.appendChild(doc.createTextNode(rows[k][1]));
          card.appendChild(div);
        }

        var linksRow = doc.createElement("div");
        linksRow.className = "eco-recipe-links";
        for (var li = 0; li < r.links.length; li++) {
          var lk = r.links[li];
          var href = resolveDynamicLinkHref(lk, data.chapter_links, ASSET_PREFIX, REPO_PREFIX, IS_EN);
          if (isSafeHref(href)) {
            var a = doc.createElement("a");
            a.className = "eco-mini-btn";
            a.href = href;
            a.textContent = IS_EN ? lk.label_en : lk.label_zh;
            linksRow.appendChild(a);
          }
        }
        var btnCalc = doc.createElement("button");
        btnCalc.type = "button";
        btnCalc.className = "eco-mini-btn";
        btnCalc.textContent = L.jumpCalc;
        btnCalc.addEventListener("click", function () { activateTab("tab-pricing", true); });
        linksRow.appendChild(btnCalc);

        var btnLic = doc.createElement("button");
        btnLic.type = "button";
        btnLic.className = "eco-mini-btn";
        btnLic.textContent = L.jumpLic;
        btnLic.addEventListener("click", function () { activateTab("tab-license", true); });
        linksRow.appendChild(btnLic);

        card.appendChild(linksRow);
        listEl.appendChild(card);
      }
    }

    [selScene, selHw, selLic, selLang].forEach(function (el) {
      el.addEventListener("change", renderWizard);
    });
    renderWizard();
  }

  /* ---------------- Tab 2: Commercial Pricing (4 Full Tables) + 3-Track Calculator ---------------- */

  function mountPricingTab() {
    var panel = doc.getElementById("tab-pricing");
    if (!panel) return;

    /* If v1 HTML put lifecycle inside tab-pricing, hide old life-body here (moved to Tab 6) */
    var oldLifeBody = doc.getElementById("life-body");
    if (oldLifeBody && panel.contains(oldLifeBody)) {
      var oldWrap = oldLifeBody.closest ? oldLifeBody.closest(".table-wrap") : null;
      if (oldWrap) {
        var prevH2 = oldWrap.previousElementSibling;
        if (prevH2 && /^h[23]$/i.test(prevH2.tagName)) prevH2.hidden = true;
        oldWrap.hidden = true;
      }
    }

    /* Ensure calculator controls exist (reuse v1/v2 controls if present, else build them) */
    if (!doc.getElementById("calc-bars")) {
      var h2c = doc.createElement("h2");
      h2c.textContent = L.calcTitle + " (" + (data.cutoff_date || "2026-12-25") + ")";
      panel.appendChild(h2c);
      var pc = doc.createElement("p");
      pc.textContent = L.calcIntro;
      panel.appendChild(pc);

      var cg = doc.createElement("div");
      cg.className = "calc-grid";
      var sliderSpecs = [
        ["calc-turns", "val-turns", L.turns, 1, 40, 1, 10],
        ["calc-turnsec", "val-turnsec", L.turnSec, 10, 60, 5, 30],
        ["calc-cache", "val-cache", L.cache, 0, 95, 5, 95],
        ["calc-standby", "val-standby", L.standby, 0, 50, 5, 15],
        ["calc-monthly", "val-monthly", L.monthly, 50000, 2000000, 50000, 300000]
      ];
      for (var s = 0; s < sliderSpecs.length; s++) {
        var sp = sliderSpecs[s];
        var lbl = doc.createElement("label");
        lbl.className = "calc-field";
        var head = doc.createElement("span");
        head.className = "calc-field-head";
        var s1 = doc.createElement("span");
        s1.textContent = sp[2];
        var s2 = doc.createElement("span");
        s2.id = sp[1];
        head.appendChild(s1);
        head.appendChild(s2);
        var inp = doc.createElement("input");
        inp.id = sp[0];
        inp.type = "range";
        inp.min = String(sp[3]);
        inp.max = String(sp[4]);
        inp.step = String(sp[5]);
        inp.value = String(sp[6]);
        lbl.appendChild(head);
        lbl.appendChild(inp);
        cg.appendChild(lbl);
      }
      var togglesBox = doc.createElement("div");
      togglesBox.className = "calc-field";
      var t1 = doc.createElement("label");
      t1.className = "calc-toggle";
      var cb1 = doc.createElement("input");
      cb1.id = "calc-video";
      cb1.type = "checkbox";
      var sp1 = doc.createElement("span");
      sp1.textContent = L.videoToggle;
      t1.appendChild(cb1);
      t1.appendChild(sp1);
      var t2 = doc.createElement("label");
      t2.className = "calc-toggle";
      var cb2 = doc.createElement("input");
      cb2.id = "calc-ha";
      cb2.type = "checkbox";
      cb2.checked = true;
      var sp2 = doc.createElement("span");
      sp2.textContent = L.haToggle;
      t2.appendChild(cb2);
      t2.appendChild(sp2);
      togglesBox.appendChild(t1);
      togglesBox.appendChild(t2);
      cg.appendChild(togglesBox);
      panel.appendChild(cg);

      var bars = doc.createElement("div");
      bars.id = "calc-bars";
      bars.className = "calc-bars";
      bars.setAttribute("aria-live", "polite");
      panel.appendChild(bars);

      var h3b = doc.createElement("h3");
      h3b.textContent = L.beHeading;
      panel.appendChild(h3b);

      var beWrap = doc.createElement("div");
      beWrap.className = "table-wrap";
      var beTbl = doc.createElement("table");
      beTbl.className = "eco-table";
      var beHead = doc.createElement("thead");
      var beTr = doc.createElement("tr");
      for (var c = 0; c < L.beCols.length; c++) {
        var th = doc.createElement("th");
        th.scope = "col";
        th.textContent = L.beCols[c];
        beTr.appendChild(th);
      }
      beHead.appendChild(beTr);
      var beBody = doc.createElement("tbody");
      beBody.id = "calc-be-body";
      beTbl.appendChild(beHead);
      beTbl.appendChild(beBody);
      beWrap.appendChild(beTbl);
      panel.appendChild(beWrap);
    }

    var calcBars = doc.getElementById("calc-bars");
    var calcBeBody = doc.getElementById("calc-be-body");
    var inTurns = doc.getElementById("calc-turns");
    var inTurnSec = doc.getElementById("calc-turnsec");
    var inCache = doc.getElementById("calc-cache");
    var inVideo = doc.getElementById("calc-video");
    var inStandby = doc.getElementById("calc-standby");
    var inMonthly = doc.getElementById("calc-monthly");
    var inHa = doc.getElementById("calc-ha");

    /* Smoothly append v3.0 concurrency (C_peak), utilization (u), and GPU SKU controls into existing .calc-grid */
    var calcGrid = panel.querySelector(".calc-grid");
    var inCpeak = doc.getElementById("calc-cpeak");
    var inUtil = doc.getElementById("calc-util");
    var inGpuSku = doc.getElementById("calc-gpu-sku");
    var tcoCapNote = doc.getElementById("calc-tco-cap-note");
    if (calcGrid && !inCpeak) {
      var cpeakLbl = doc.createElement("label");
      cpeakLbl.className = "calc-field";
      var cpeakHead = doc.createElement("span");
      cpeakHead.className = "calc-field-head";
      var cpName = doc.createElement("span");
      cpName.textContent = L.peakConcurrency;
      var cpVal = doc.createElement("span");
      cpVal.id = "val-cpeak";
      cpeakHead.appendChild(cpName);
      cpeakHead.appendChild(cpVal);
      inCpeak = doc.createElement("input");
      inCpeak.id = "calc-cpeak";
      inCpeak.type = "range";
      inCpeak.min = "0";
      inCpeak.max = "500";
      inCpeak.step = "5";
      inCpeak.value = "0";
      cpeakLbl.appendChild(cpeakHead);
      cpeakLbl.appendChild(inCpeak);
      calcGrid.appendChild(cpeakLbl);

      var utilLbl = doc.createElement("label");
      utilLbl.className = "calc-field";
      var utilHead = doc.createElement("span");
      utilHead.className = "calc-field-head";
      var uName = doc.createElement("span");
      uName.textContent = L.utilizationU;
      var uVal = doc.createElement("span");
      uVal.id = "val-util";
      utilHead.appendChild(uName);
      utilHead.appendChild(uVal);
      inUtil = doc.createElement("input");
      inUtil.id = "calc-util";
      inUtil.type = "range";
      inUtil.min = "15";
      inUtil.max = "80";
      inUtil.step = "1";
      inUtil.value = "32";
      utilLbl.appendChild(utilHead);
      utilLbl.appendChild(inUtil);
      calcGrid.appendChild(utilLbl);

      var skuLbl = doc.createElement("label");
      skuLbl.className = "calc-field";
      var skuHead = doc.createElement("span");
      skuHead.className = "calc-field-head";
      var sName = doc.createElement("span");
      sName.textContent = L.gpuSkuLabel;
      skuHead.appendChild(sName);
      inGpuSku = doc.createElement("select");
      inGpuSku.id = "calc-gpu-sku";
      inGpuSku.className = "wb-select";
      ["default", "l4_24g", "a800_80g", "h100_80g"].forEach(function (sk) {
        var o = doc.createElement("option");
        o.value = sk;
        o.textContent = IS_EN ? GPU_SKU_PROFILES[sk].label_en : GPU_SKU_PROFILES[sk].label_zh;
        inGpuSku.appendChild(o);
      });
      skuLbl.appendChild(skuHead);
      skuLbl.appendChild(inGpuSku);
      calcGrid.appendChild(skuLbl);
    }
    if (calcBars && !tcoCapNote && calcBars.parentNode) {
      tcoCapNote = doc.createElement("div");
      tcoCapNote.id = "calc-tco-cap-note";
      tcoCapNote.className = "eco-workload-bar";
      tcoCapNote.hidden = true;
      calcBars.parentNode.insertBefore(tcoCapNote, calcBars);
    }

    function updateCalculator() {
      if (!calcBars || !data.pricing_tracks) return;
      var K = Number(inTurns ? inTurns.value : 10);
      var turnSec = Number(inTurnSec ? inTurnSec.value : 30);
      var cachePct = Number(inCache ? inCache.value : 95);
      var videoOn = Boolean(inVideo && inVideo.checked);
      var standbyPct = Number(inStandby ? inStandby.value : 15);
      var monthlyMins = Number(inMonthly ? inMonthly.value : 300000);
      var dualHa = Boolean(!inHa || inHa.checked);
      var peakC = Number(inCpeak ? inCpeak.value : 0);
      var utilU = Number(inUtil ? inUtil.value : 32);
      var gpuSku = inGpuSku ? inGpuSku.value : "default";

      var calc = computeThreeTrackCosts(
        {
          turnsK: K,
          turnSec: turnSec,
          cachePct: cachePct,
          videoOn: videoOn,
          standbyPct: standbyPct,
          monthlyMins: monthlyMins,
          dualHa: dualHa,
          peakConcurrency: peakC,
          utilizationU: utilU,
          gpuSku: gpuSku
        },
        data.pricing_tracks.self_hosted
      );

      var lblMap = IS_EN ? {
        "val-turns": K + " turns",
        "val-turnsec": turnSec + " s/turn (" + calc.callMins.toFixed(1) + " min total)",
        "val-cache": cachePct + "%",
        "val-standby": standbyPct + "%",
        "val-monthly": Math.round(monthlyMins / 1000) + "k min/mo",
        "val-cpeak": peakC > 0 ? (peakC + " streams") : "Auto (from volume)",
        "val-util": utilU + "%"
      } : {
        "val-turns": K + " 轮",
        "val-turnsec": turnSec + " 秒/轮（总计 " + calc.callMins.toFixed(1) + " 分钟）",
        "val-cache": cachePct + "%",
        "val-standby": standbyPct + "%",
        "val-monthly": Math.round(monthlyMins / 10000) + " 万分钟/月",
        "val-cpeak": peakC > 0 ? (peakC + " 路峰值") : "按月量自动推算",
        "val-util": utilU + "%"
      };
      Object.keys(lblMap).forEach(function (id) {
        var el = doc.getElementById(id);
        if (el) el.textContent = lblMap[id];
      });

      if (tcoCapNote) {
        if (gpuSku !== "default" || peakC > 0) {
          var prof = GPU_SKU_PROFILES[calc.skuKey] || GPU_SKU_PROFILES.default;
          tcoCapNote.textContent = L.tcoCapSummary(
            calc.nodesRequired,
            calc.effectiveCapMins,
            calc.utilizationU,
            IS_EN ? prof.quantNote_en : prof.quantNote_zh
          );
          tcoCapNote.hidden = false;
        } else {
          tcoCapNote.hidden = true;
        }
      }

      var rows = [
        {
          name: IS_EN ? "Meta Muse Realtime Voice (per-sec audio)" : "Meta Muse Realtime Voice（纯语音按秒）",
          cost: calc.metaMuse,
          detail: IS_EN
            ? (videoOn ? "Audio-only full-duplex ($0.02/min; no native video input)" : "Linear $0.02/min, immune to O(K^2) turn growth")
            : (videoOn ? "仅支持纯语音全双工（不含原生视频输入）· $0.02/min + 异步委派" : "按秒线性 $0.02/min，不随轮次 K 膨胀")
        },
        {
          name: IS_EN
            ? ("Google gemini-live-1 (Token + " + cachePct + "% implicit cache)")
            : ("Google gemini-live-1（Token + " + cachePct + "% 隐式缓存）"),
          cost: calc.geminiLive1PerMin,
          detail: IS_EN
            ? ("Without cache (0%): " + fmtUsd(calc.geminiLive1NoCache) + "/min" + (videoOn ? " (incl. 1 FPS video $0.015/min)" : ""))
            : ("若关缓存（0%）同参数将涨至 " + fmtUsd(calc.geminiLive1NoCache) + "/min" + (videoOn ? "（含 1 FPS 视频 $0.015/min）" : ""))
        },
        {
          name: IS_EN
            ? ("OpenAI gpt-live-1.2 (" + (videoOn ? "AV $0.07/min" : "Audio $0.05/min") + " + backend LLM)")
            : ("OpenAI gpt-live-1.2（" + (videoOn ? "音视频 $0.07/min" : "纯音频 $0.05/min") + " + 后端 LLM）"),
          cost: calc.gptLive12,
          detail: IS_EN
            ? "Per-second media + $0.02/min standby + ~$0.008/min cached backend LLM"
            : "前端按秒 + 待机 $0.02/min + 后端缓存 LLM 约 $0.008/min"
        },
        {
          name: IS_EN ? "xAI Grok Voice 3.0 ($0.08/min)" : "xAI Grok Voice 3.0（按秒 $0.08/min）",
          cost: calc.xaiGrok,
          detail: IS_EN ? "Includes ZDR / DTMF / remote MCP (audio-only)" : "含 ZDR 零留存 / DTMF / 远程 MCP（纯语音）"
        },
        {
          name: IS_EN
            ? ("Google gemini-live-duplex-1 (" + (videoOn ? "AV $0.105/min" : "Audio $0.09/min") + ")")
            : ("Google gemini-live-duplex-1（" + (videoOn ? "音视频 $0.105/min" : "纯音频 $0.09/min") + "）"),
          cost: calc.geminiDuplex1,
          detail: IS_EN ? "Native full-duplex linear billing + $0.02/min standby" : "真全双工按秒线性计费 + 待机 $0.02/min（不含后台思考 token）"
        },
        {
          name: IS_EN
            ? ("Self-Hosted Open Omni (" + (dualHa ? "Dual-GPU HA " : "Single-floor ") + fmtMoney(calc.fixedMonth) + "/mo)")
            : ("自建开源全模态（" + (dualHa ? "双卡 HA 固定 " : "理论单卡下限 ") + fmtMoney(calc.fixedMonth) + "/月）"),
          cost: calc.selfHostPerMin,
          detail: IS_EN
            ? ("Amortized over " + Math.round(monthlyMins / 1000) + "k min/mo + " + fmtUsd(calc.marginal) + "/min compute/transport")
            : ("按月通话 " + Math.round(monthlyMins / 10000) + " 万分钟摊薄 + 边际算力传输 " + fmtUsd(calc.marginal) + "/min")
        }
      ];

      var maxCost = 0.01;
      var minCost = 999;
      for (var r = 0; r < rows.length; r++) {
        if (rows[r].cost > maxCost) maxCost = rows[r].cost;
        if (rows[r].cost < minCost) minCost = rows[r].cost;
      }

      clear(calcBars);
      for (var j = 0; j < rows.length; j++) {
        var item = rows[j];
        var wrap = doc.createElement("div");
        wrap.className = "calc-bar-row";
        var top = doc.createElement("div");
        top.className = "calc-bar-top";
        var nm = doc.createElement("span");
        nm.textContent = item.name;
        var val = doc.createElement("span");
        val.textContent = IS_EN
          ? (fmtUsd(item.cost) + " / min (~" + fmtMoney(item.cost * monthlyMins) + "/mo)")
          : (fmtUsd(item.cost) + " / 分钟（月账单约 " + fmtMoney(item.cost * monthlyMins) + "）");
        top.appendChild(nm);
        top.appendChild(val);
        wrap.appendChild(top);

        var track = doc.createElement("div");
        track.className = "calc-bar-track";
        var fill = doc.createElement("div");
        var pct = Math.max(4, Math.min(100, (item.cost / maxCost) * 100));
        var cls = "calc-bar-fill";
        if (item.cost <= minCost * 1.15) cls += " calc-bar-fill--best";
        else if (item.cost >= 0.08) cls += " calc-bar-fill--high";
        else if (item.cost >= 0.05) cls += " calc-bar-fill--warn";
        fill.className = cls;
        fill.style.width = pct.toFixed(1) + "%";
        track.appendChild(fill);
        wrap.appendChild(track);

        var sub = doc.createElement("div");
        sub.className = "calc-bar-sub";
        sub.textContent = item.detail;
        wrap.appendChild(sub);
        calcBars.appendChild(wrap);
      }

      if (calcBeBody) {
        clear(calcBeBody);
        for (var b = 0; b < rows.length - 1; b++) {
          var apiRow = rows[b];
          var tr = doc.createElement("tr");
          var td1 = doc.createElement("td");
          td1.textContent = apiRow.name;
          var td2 = doc.createElement("td");
          td2.textContent = fmtUsd(apiRow.cost) + "/min";
          var td3 = doc.createElement("td");
          var diff = apiRow.cost - calc.marginal;
          if (diff <= 0.0005) {
            td3.textContent = IS_EN ? "Never breaks even (API <= marginal cost)" : "自建永不回本（API 低于边际成本）";
          } else {
            var mStar = Math.ceil(calc.fixedMonth / diff);
            var verdict = monthlyMins >= mStar
              ? (IS_EN ? "At this volume: Self-host saves more" : "当前规模：自建更省")
              : (IS_EN ? "At this volume: Commercial API is cheaper" : "当前规模：用 API 更省");
            td3.textContent = Math.round(mStar).toLocaleString("en-US") + (IS_EN ? " min/mo (" : " 分钟/月（") + verdict + (IS_EN ? ")" : "）");
          }
          tr.appendChild(td1);
          tr.appendChild(td2);
          tr.appendChild(td3);
          calcBeBody.appendChild(tr);
        }
      }
    }

    [inTurns, inTurnSec, inCache, inVideo, inStandby, inMonthly, inHa, inCpeak, inUtil, inGpuSku].forEach(function (ctrl) {
      if (!ctrl) return;
      ctrl.addEventListener("input", updateCalculator);
      ctrl.addEventListener("change", updateCalculator);
    });
    updateCalculator();

    /* ---- Render ALL 4 Previously-Missing Commercial Pricing Tables ---- */
    var cp = data.commercial_pricing || (data.pricing_tracks && data.pricing_tracks.reference_tables) || {};
    var sttList = cp.streaming_stt_usd_per_min || cp.streaming_stt || [];
    var ttsList = cp.streaming_tts_rates || cp.streaming_tts || [];
    var s2sList = cp.native_s2s_apis || [];
    var archList = cp.architecture_cost_comparison_usd_per_min || cp.architecture_comparison || [];
    var orchList = cp.orchestration_platforms || [];
    var wl = cp.reference_workload || {};

    var tablesHost = doc.getElementById("pricing-ref-tables") || doc.getElementById("pricing-full-tables");
    if (!tablesHost) {
      tablesHost = doc.createElement("div");
      tablesHost.id = "pricing-ref-tables";
      panel.appendChild(tablesHost);
    }
    clear(tablesHost);

    var secH2 = doc.createElement("h2");
    secH2.className = "eco-subsec-title";
    secH2.textContent = L.pricingTablesTitle;
    tablesHost.appendChild(secH2);

    if (wl && wl.duration_min) {
      var wlBar = doc.createElement("div");
      wlBar.className = "eco-workload-bar";
      wlBar.textContent =
        L.refWorkloadPrefix +
        wl.duration_min + (IS_EN ? " min call, " : " 分钟通话，") +
        wl.turns + (IS_EN ? " turns, " : " 轮对话，") +
        (wl.agent_chars_synthesized || 2040) + (IS_EN ? " synthesized chars, " : " 合成字符，") +
        (wl.barge_in_tts_waste_pct || 20) + (IS_EN ? "% barge-in TTS waste, " : "% 打断废音损耗，") +
        (wl.system_prompt_text_tokens || 1000) + " sys-prompt tokens.";
      tablesHost.appendChild(wlBar);
    }

    var filterBar = doc.createElement("div");
    filterBar.className = "wb-toolbar";
    var pricingFilter = doc.createElement("input");
    pricingFilter.id = "pricing-tables-filter";
    pricingFilter.className = "wb-search";
    pricingFilter.type = "search";
    pricingFilter.autocomplete = "off";
    pricingFilter.placeholder = L.pricingFilterPh;
    filterBar.appendChild(pricingFilter);
    tablesHost.appendChild(filterBar);

    var tablesContainer = doc.createElement("div");
    tablesHost.appendChild(tablesContainer);

    function appendStaticTable(parent, title, headers, rowsData) {
      var h3 = doc.createElement("h3");
      h3.className = "eco-subsec-title";
      h3.textContent = title + " (" + rowsData.length + ")";
      parent.appendChild(h3);

      var wrap = doc.createElement("div");
      wrap.className = "table-wrap";
      wrap.setAttribute("tabindex", "0");
      wrap.setAttribute("role", "region");
      wrap.setAttribute("aria-label", title);
      var tbl = doc.createElement("table");
      tbl.className = "eco-table";
      var thead = doc.createElement("thead");
      var trh = doc.createElement("tr");
      for (var c = 0; c < headers.length; c++) {
        var th = doc.createElement("th");
        th.scope = "col";
        th.textContent = headers[c];
        trh.appendChild(th);
      }
      thead.appendChild(trh);
      var tbody = doc.createElement("tbody");
      for (var r = 0; r < rowsData.length; r++) {
        var tr = doc.createElement("tr");
        for (var j = 0; j < rowsData[r].length; j++) {
          var td = doc.createElement("td");
          td.textContent = rowsData[r][j] === null || rowsData[r][j] === undefined ? "—" : String(rowsData[r][j]);
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
      tbl.appendChild(thead);
      tbl.appendChild(tbody);
      wrap.appendChild(tbl);
      parent.appendChild(wrap);
    }

    function renderAllPricingTables() {
      clear(tablesContainer);
      var q = norm(pricingFilter.value);
      function matchQ(obj) {
        return !q || norm(JSON.stringify(obj)).indexOf(q) !== -1;
      }

      /* 1. Streaming STT */
      var sttRows = sttList.filter(matchQ).map(function (r) {
        return [
          r.provider_model || "",
          formatCommercialRate(r, "stt", LANG),
          r.billing_basis || "—",
          r.note || "—"
        ];
      });
      appendStaticTable(
        tablesContainer,
        L.tblSttTitle,
        IS_EN ? ["Provider & Model", "USD / Min", "Billing Basis", "Notes"] : ["厂商与模型", "每分钟单价 (USD)", "计费口径", "说明"],
        sttRows
      );

      /* 2. Streaming TTS */
      var ttsRows = ttsList.filter(matchQ).map(function (r) {
        return [
          r.provider_model || "",
          formatCommercialRate(r, "tts", LANG),
          formatCommercialRate(r, "tts_callmin", LANG),
          r.billing_basis || "—",
          r.note || "—"
        ];
      });
      appendStaticTable(
        tablesContainer,
        L.tblTtsTitle,
        IS_EN ? ["Provider & Model", "Published Unit Rate", "Est. $/Call-Min", "Billing Basis", "Notes"] : ["厂商与模型", "官方标价", "参考通话折算 $/min", "计费口径", "说明与调价提示"],
        ttsRows
      );

      /* 3. Native S2S APIs */
      var s2sRows = s2sList.filter(matchQ).map(function (r) {
        return [
          r.provider_model || "",
          formatCommercialRate(r, "s2s", LANG),
          r.billing_basis || "—",
          r.note || "—"
        ];
      });
      appendStaticTable(
        tablesContainer,
        L.tblS2sTitle,
        IS_EN ? ["Provider & Endpoint", "Effective Rate & Cache", "Billing Model", "Notes"] : ["厂商与实时端点", "单价与缓存机制", "计费方式", "说明"],
        s2sRows
      );

      /* 4. Orchestration Platforms + Architecture Cost Comparison */
      var combinedArchRows = [];
      orchList.filter(matchQ).forEach(function (o) {
        var rng = Array.isArray(o.platform_overhead_usd_per_min_range)
          ? (fmtUsd(o.platform_overhead_usd_per_min_range[0], 3) + "–" + fmtUsd(o.platform_overhead_usd_per_min_range[1], 3) + "/min")
          : (Array.isArray(o.all_in_est_usd_per_min_range)
              ? ("All-in " + fmtUsd(o.all_in_est_usd_per_min_range[0], 3) + "–" + fmtUsd(o.all_in_est_usd_per_min_range[1], 3) + "/min")
              : "—");
        combinedArchRows.push([
          (IS_EN ? "[Platform] " : "【编排平台】") + (o.platform || ""),
          rng,
          o.pricing_model || o.billing_basis || "—",
          o.note || "—"
        ]);
      });
      archList.filter(matchQ).forEach(function (a) {
        var rng = (typeof a.usd_per_min_low === "number" && typeof a.usd_per_min_high === "number")
          ? (fmtUsd(a.usd_per_min_low, 4) + "–" + fmtUsd(a.usd_per_min_high, 4) + "/min")
          : "—";
        combinedArchRows.push([
          (IS_EN ? "[Architecture] " : "【端到端架构】") + (a.stack || ""),
          rng,
          IS_EN ? "End-to-end call-minute estimate" : "端到端通话每分钟综合估算",
          a.note || "—"
        ]);
      });
      appendStaticTable(
        tablesContainer,
        L.tblOrchTitle,
        IS_EN ? ["Platform / Architecture Stack", "USD / Min Range", "Pricing Basis", "Notes"] : ["编排平台 / 架构路线", "每分钟成本区间 (USD)", "计价口径", "说明"],
        combinedArchRows
      );
    }

    pricingFilter.addEventListener("input", renderAllPricingTables);
    renderAllPricingTables();
  }

  /* ---------------- Tab 3: Seven Same-Harness SOTA Matrices ---------------- */

  function mountSotaTab() {
    var panel = doc.getElementById("tab-sota");
    if (!panel) return;
    var sotaChips = doc.getElementById("sota-chips");
    var sotaProto = doc.getElementById("sota-proto");
    var sotaSubChips = doc.getElementById("sota-subchips");
    var sotaFilter = doc.getElementById("sota-filter");
    var sotaHead = doc.getElementById("sota-thead");
    var sotaBody = doc.getElementById("sota-tbody");

    if (!sotaChips || !sotaHead || !sotaBody) {
      clear(panel);
      sotaChips = doc.createElement("div"); sotaChips.id = "sota-chips"; sotaChips.className = "wb-chips"; panel.appendChild(sotaChips);
      sotaProto = doc.createElement("div"); sotaProto.id = "sota-proto"; sotaProto.className = "eco-proto"; panel.appendChild(sotaProto);
      sotaSubChips = doc.createElement("div"); sotaSubChips.id = "sota-subchips"; sotaSubChips.className = "wb-chips"; panel.appendChild(sotaSubChips);
      var tb = doc.createElement("div"); tb.className = "wb-toolbar";
      sotaFilter = doc.createElement("input"); sotaFilter.id = "sota-filter"; sotaFilter.className = "wb-search"; sotaFilter.type = "search";
      tb.appendChild(sotaFilter); panel.appendChild(tb);
      var tw = doc.createElement("div"); tw.className = "table-wrap";
      var tbl = doc.createElement("table"); tbl.className = "eco-table";
      sotaHead = doc.createElement("thead"); sotaHead.id = "sota-thead";
      sotaBody = doc.createElement("tbody"); sotaBody.id = "sota-tbody";
      tbl.appendChild(sotaHead); tbl.appendChild(sotaBody); tw.appendChild(tbl); panel.appendChild(tw);
    }

    /* Add commercial/openness & parameter-size filters into toolbar */
    var toolbar = sotaFilter ? sotaFilter.parentNode : null;
    var selOpen = doc.getElementById("sota-open-filter");
    var selParam = doc.getElementById("sota-param-filter");
    if (toolbar && !selOpen) {
      selOpen = doc.createElement("select");
      selOpen.id = "sota-open-filter";
      selOpen.className = "wb-select";
      L.sotaOpenFilter.forEach(function (pair) {
        var o = doc.createElement("option"); o.value = pair[0]; o.textContent = pair[1]; selOpen.appendChild(o);
      });
      toolbar.appendChild(selOpen);
    }
    if (toolbar && !selParam) {
      selParam = doc.createElement("select");
      selParam.id = "sota-param-filter";
      selParam.className = "wb-select";
      L.sotaParamFilter.forEach(function (pair) {
        var o = doc.createElement("option"); o.value = pair[0]; o.textContent = pair[1]; selParam.appendChild(o);
      });
      toolbar.appendChild(selParam);
    }

    var sotaState = { mIdx: 0, tIdx: 0 };

    function renderSota() {
      var mats = Array.isArray(data.sota_matrices) ? data.sota_matrices : [];
      if (!mats.length) return;
      if (sotaState.mIdx >= mats.length) sotaState.mIdx = 0;
      var mat = mats[sotaState.mIdx];

      clear(sotaChips);
      for (var i = 0; i < mats.length; i++) {
        (function (idx, m) {
          var btn = doc.createElement("button");
          btn.type = "button";
          btn.className = "wb-chip" + (idx === sotaState.mIdx ? " is-active" : "");
          btn.setAttribute("role", "tab");
          btn.setAttribute("aria-selected", idx === sotaState.mIdx ? "true" : "false");
          btn.textContent = (idx + 1) + ". " + m.title + " (" + m.total_rows + ")";
          btn.addEventListener("click", function () {
            sotaState.mIdx = idx;
            sotaState.tIdx = 0;
            renderSota();
          });
          sotaChips.appendChild(btn);
        })(i, mats[i]);
      }

      if (sotaProto) {
        clear(sotaProto);
        var p1 = doc.createElement("p");
        p1.textContent = (IS_EN ? "Chapter: " : "归属章节：") + mat.chapter_ref + (IS_EN ? " | Dataset: " : " ｜ 数据集与划分：") + ((mat.protocol && mat.protocol.dataset) || "—");
        var p2 = doc.createElement("p");
        p2.textContent = (IS_EN ? "Metric: " : "指标口径：") + ((mat.protocol && mat.protocol.metric) || "—") + (IS_EN ? " | Baseline: " : " ｜ 基线：") + ((mat.protocol && mat.protocol.baseline) || "—");
        var p3 = doc.createElement("p");
        p3.textContent = (IS_EN ? "Same-Harness Caveat: " : "同口径警示：") + ((mat.protocol && mat.protocol.caveat) || "—");
        sotaProto.appendChild(p1);
        sotaProto.appendChild(p2);
        sotaProto.appendChild(p3);
      }

      var tables = Array.isArray(mat.tables) ? mat.tables : [];
      if (sotaState.tIdx >= tables.length) sotaState.tIdx = 0;
      if (sotaSubChips) {
        clear(sotaSubChips);
        for (var t = 0; t < tables.length; t++) {
          (function (tidx, tbl) {
            var b = doc.createElement("button");
            b.type = "button";
            b.className = "wb-chip" + (tidx === sotaState.tIdx ? " is-active" : "");
            b.setAttribute("role", "tab");
            b.setAttribute("aria-selected", tidx === sotaState.tIdx ? "true" : "false");
            b.textContent = tbl.label + " (" + tbl.rows.length + ")";
            b.addEventListener("click", function () {
              sotaState.tIdx = tidx;
              renderSota();
            });
            sotaSubChips.appendChild(b);
          })(t, tables[t]);
        }
      }

      clear(sotaHead);
      clear(sotaBody);
      if (!tables.length) return;
      var tbl = tables[sotaState.tIdx];
      var cols = tbl.columns || [];
      var trH = doc.createElement("tr");
      for (var c = 0; c < cols.length; c++) {
        var th = doc.createElement("th");
        th.scope = "col";
        th.textContent = cols[c];
        trH.appendChild(th);
      }
      sotaHead.appendChild(trH);

      var q = norm(sotaFilter ? sotaFilter.value : "");
      var fOpen = selOpen ? selOpen.value : "ALL";
      var fParam = selParam ? selParam.value : "ALL";
      for (var r = 0; r < tbl.rows.length; r++) {
        var row = tbl.rows[r];
        if (q) {
          var rowBlob = "";
          for (var ci = 0; ci < cols.length; ci++) rowBlob += " " + String(row[cols[ci]] || "");
          if (norm(rowBlob).indexOf(q) === -1) continue;
        }
        if (fOpen !== "ALL" || fParam !== "ALL") {
          var clsInfo = classifySotaRow(row, cols);
          if (fOpen !== "ALL" && clsInfo.openness !== fOpen) continue;
          if (fParam !== "ALL" && clsInfo.paramSize !== fParam) continue;
        }
        var tr = doc.createElement("tr");
        for (var cj = 0; cj < cols.length; cj++) {
          var td = doc.createElement("td");
          var val = row[cols[cj]];
          td.textContent = val === null || val === undefined ? "—" : String(val);
          tr.appendChild(td);
        }
        sotaBody.appendChild(tr);
      }
    }

    if (sotaFilter) sotaFilter.addEventListener("input", renderSota);
    if (selOpen) selOpen.addEventListener("change", renderSota);
    if (selParam) selParam.addEventListener("change", renderSota);
    renderSota();
  }

  /* ---------------- Tab 4: Four-Layer License Traffic Light ---------------- */

  function mountLicenseTab() {
    var licQ = doc.getElementById("lic-q");
    var licLightRow = doc.getElementById("lic-lights");
    var licLayerRow = doc.getElementById("lic-layers");
    var licBody = doc.getElementById("lic-body");
    var licStatus = doc.getElementById("lic-status");
    if (!licBody) return;

    var licLight = "ALL";
    var licLayer = "ALL";
    var LAYER_EN_TO_ZH = { Code: "代码层", Weights: "权重层", Data: "数据层", Dependencies: "依赖层" };

    function renderLicenses() {
      var items = Array.isArray(data.license_gotchas) ? data.license_gotchas : [];
      var redC = 0, yellowC = 0, greenC = 0;
      for (var k = 0; k < items.length; k++) {
        if (items[k].light === "red") redC += 1;
        else if (items[k].light === "yellow") yellowC += 1;
        else greenC += 1;
      }

      if (licLightRow && !licLightRow.children.length) {
        ["ALL", "red", "yellow", "green"].forEach(function (lk) {
          var btn = doc.createElement("button");
          btn.type = "button";
          btn.className = "wb-chip" + (licLight === lk ? " is-active" : "");
          btn.textContent = L.licLights[lk];
          btn.addEventListener("click", function () {
            licLight = lk;
            Array.prototype.forEach.call(licLightRow.children, function (b, idx) {
              b.classList.toggle("is-active", ["ALL", "red", "yellow", "green"][idx] === licLight);
            });
            renderLicenses();
          });
          licLightRow.appendChild(btn);
        });
      }

      if (licLayerRow && !licLayerRow.children.length) {
        L.licLayers.forEach(function (ly) {
          var btn = doc.createElement("button");
          btn.type = "button";
          btn.className = "wb-chip" + (licLayer === ly ? " is-active" : "");
          btn.textContent = ly === "ALL" ? L.licAllLayers : ly;
          btn.addEventListener("click", function () {
            licLayer = ly;
            Array.prototype.forEach.call(licLayerRow.children, function (b, idx) {
              b.classList.toggle("is-active", L.licLayers[idx] === licLayer);
            });
            renderLicenses();
          });
          licLayerRow.appendChild(btn);
        });
      }

      clear(licBody);
      var q = norm(licQ ? licQ.value : "");
      var shown = 0;
      for (var i = 0; i < items.length; i++) {
        var it = items[i];
        if (licLight !== "ALL" && it.light !== licLight) continue;
        if (licLayer !== "ALL") {
          var layersArr = Array.isArray(it.layers) ? it.layers : [];
          var altLayer = LAYER_EN_TO_ZH[licLayer] || licLayer;
          if (layersArr.indexOf(licLayer) === -1 && layersArr.indexOf(altLayer) === -1) continue;
        }
        if (q && norm(it.id + " " + it.project + " " + it.code + " " + it.trap).indexOf(q) === -1) continue;
        shown += 1;

        var tr = doc.createElement("tr");
        var td0 = doc.createElement("td");
        var c0 = doc.createElement("code");
        c0.textContent = it.id;
        td0.appendChild(c0);
        tr.appendChild(td0);

        var td1 = doc.createElement("td");
        var pill = doc.createElement("span");
        pill.className = "eco-pill eco-pill--" + (it.light === "red" ? "red" : (it.light === "yellow" ? "yellow" : "green"));
        pill.textContent = IS_EN
          ? (it.light === "red" ? "Red" : (it.light === "yellow" ? "Yellow" : "Green"))
          : (it.light === "red" ? "红灯" : (it.light === "yellow" ? "黄灯" : "绿灯"));
        td1.appendChild(pill);
        tr.appendChild(td1);

        var td2 = doc.createElement("td");
        td2.textContent = it.project;
        var lyDiv = doc.createElement("div");
        lyDiv.className = "gl-en";
        lyDiv.textContent = (IS_EN ? "Layers: " : "触发层：") + (it.layers || []).join(" / ") + (IS_EN ? " · Code: " : " · 代码：") + it.code;
        td2.appendChild(lyDiv);
        tr.appendChild(td2);

        var td3 = doc.createElement("td");
        td3.textContent = it.trap;
        tr.appendChild(td3);
        licBody.appendChild(tr);
      }
      if (licStatus) licStatus.textContent = L.licStatus(shown, items.length, redC, yellowC, greenC);
    }

    if (licQ) licQ.addEventListener("input", renderLicenses);
    renderLicenses();

    /* Global Audio AI Regulatory Timeline Panel inside #tab-license (pure DOM API) */
    var regs = Array.isArray(data.regulations) ? data.regulations : [];
    var licPanel = doc.getElementById("tab-license") || (licBody.closest ? licBody.closest("section") : null);
    if (licPanel && regs.length) {
      var existingReg = doc.getElementById("eco-regulations-block");
      if (existingReg && existingReg.parentNode) existingReg.parentNode.removeChild(existingReg);

      var regBlock = doc.createElement("div");
      regBlock.id = "eco-regulations-block";

      var regH2 = doc.createElement("h2");
      regH2.className = "eco-subsec-title";
      regH2.textContent = L.regTitle;
      regBlock.appendChild(regH2);

      var regP = doc.createElement("p");
      regP.textContent = L.regIntro;
      regBlock.appendChild(regP);

      var regToolbar = doc.createElement("div");
      regToolbar.className = "wb-toolbar";
      var regQ = doc.createElement("input");
      regQ.id = "reg-q";
      regQ.className = "wb-search";
      regQ.type = "search";
      regQ.autocomplete = "off";
      regQ.placeholder = L.regFilterPh;
      regToolbar.appendChild(regQ);
      regBlock.appendChild(regToolbar);

      var regChips = doc.createElement("div");
      regChips.id = "reg-status-chips";
      regChips.className = "wb-chips";
      var regStatusFilter = "ALL";
      var regStatusKeys = ["ALL", "in_force", "enacted", "pending"];
      regStatusKeys.forEach(function (sk) {
        var b = doc.createElement("button");
        b.type = "button";
        b.className = "wb-chip" + (sk === "ALL" ? " is-active" : "");
        b.textContent = L.regStatuses[sk];
        b.addEventListener("click", function () {
          regStatusFilter = sk;
          Array.prototype.forEach.call(regChips.children, function (btn, idx) {
            btn.classList.toggle("is-active", regStatusKeys[idx] === regStatusFilter);
          });
          renderRegulations();
        });
        regChips.appendChild(b);
      });
      regBlock.appendChild(regChips);

      var regStatusEl = doc.createElement("div");
      regStatusEl.id = "reg-status";
      regStatusEl.className = "wb-status";
      regStatusEl.setAttribute("aria-live", "polite");
      regBlock.appendChild(regStatusEl);

      var regWrap = doc.createElement("div");
      regWrap.className = "table-wrap";
      regWrap.setAttribute("tabindex", "0");
      regWrap.setAttribute("role", "region");
      regWrap.setAttribute("aria-label", L.regTitle);
      var regTbl = doc.createElement("table");
      regTbl.className = "eco-table";
      var regHead = doc.createElement("thead");
      var regTrH = doc.createElement("tr");
      L.regCols.forEach(function (colTitle) {
        var th = doc.createElement("th");
        th.scope = "col";
        th.textContent = colTitle;
        regTrH.appendChild(th);
      });
      regHead.appendChild(regTrH);
      var regBody = doc.createElement("tbody");
      regBody.id = "reg-body";
      regTbl.appendChild(regHead);
      regTbl.appendChild(regBody);
      regWrap.appendChild(regTbl);
      regBlock.appendChild(regWrap);
      licPanel.appendChild(regBlock);

      function renderRegulations() {
        clear(regBody);
        var hits = filterRegulations(regs, regQ.value, regStatusFilter);
        regStatusEl.textContent = L.regStatusText(hits.length, regs.length);
        for (var i = 0; i < hits.length; i++) {
          var r = hits[i];
          var tr = doc.createElement("tr");

          var tdId = doc.createElement("td");
          var codeId = doc.createElement("code");
          codeId.textContent = r.id;
          tdId.appendChild(codeId);
          tr.appendChild(tdId);

          var tdSt = doc.createElement("td");
          var pill = doc.createElement("span");
          var pillCls = r.status === "pending"
            ? "eco-pill--yellow"
            : (r.status === "enacted" ? "eco-pill--blue" : "eco-pill--red");
          pill.className = "eco-pill " + pillCls;
          pill.textContent = L.regStatuses[r.status] || r.status;
          tdSt.appendChild(pill);
          tr.appendChild(tdSt);

          var tdStatute = doc.createElement("td");
          var stStrong = doc.createElement("strong");
          stStrong.textContent = IS_EN ? (r.statute_en || r.statute_zh) : (r.statute_zh || r.statute_en);
          tdStatute.appendChild(stStrong);
          var jurDiv = doc.createElement("div");
          jurDiv.className = "gl-en";
          jurDiv.textContent = IS_EN ? (r.jurisdiction_en || r.jurisdiction_zh) : (r.jurisdiction_zh || r.jurisdiction_en);
          tdStatute.appendChild(jurDiv);
          tr.appendChild(tdStatute);

          var tdEff = doc.createElement("td");
          tdEff.textContent = IS_EN ? (r.effective_en || r.effective_zh) : (r.effective_zh || r.effective_en);
          tr.appendChild(tdEff);

          var tdScope = doc.createElement("td");
          tdScope.textContent = IS_EN ? (r.scope_en || r.scope_zh) : (r.scope_zh || r.scope_en);
          tr.appendChild(tdScope);

          var tdAct = doc.createElement("td");
          tdAct.textContent = IS_EN ? (r.action_en || r.action_zh) : (r.action_zh || r.action_en);
          tr.appendChild(tdAct);

          regBody.appendChild(tr);
        }
      }

      regQ.addEventListener("input", renderRegulations);
      renderRegulations();
    }
  }

  /* ---------------- Tab 5: Evaluation Metric Rulers (7 Metrics) ---------------- */

  function mountMetricsTab() {
    var box = doc.getElementById("metric-rulers");
    if (!box) return;
    clear(box);
    var list = Array.isArray(data.metric_rulers) ? data.metric_rulers : [];
    for (var i = 0; i < list.length; i++) {
      var m = list[i];
      var card = doc.createElement("article");
      card.className = "ruler-card";

      var head = doc.createElement("div");
      head.className = "ruler-head";
      var h3 = doc.createElement("h3");
      h3.textContent = IS_EN ? (m.name_en || m.name) : m.name;
      var dir = doc.createElement("span");
      dir.className = "gl-badge";
      dir.textContent = (IS_EN ? (m.direction_en || m.direction) : m.direction) + (IS_EN ? " · Unit: " : " · 单位：") + (IS_EN ? (m.unit_en || m.unit) : m.unit);
      head.appendChild(h3);
      head.appendChild(dir);
      card.appendChild(head);

      var tiers = doc.createElement("div");
      tiers.className = "ruler-tiers";
      for (var t = 0; t < (m.tiers || []).length; t++) {
        var trItem = m.tiers[t];
        var tdv = doc.createElement("div");
        tdv.className = "ruler-tier ruler-tier--" + trItem.level;
        var st = doc.createElement("strong");
        st.textContent = (IS_EN ? (trItem.label_en || trItem.label) : trItem.label) + " · " + (IS_EN ? (trItem.range_en || trItem.range) : trItem.range);
        var desc = doc.createElement("div");
        desc.textContent = IS_EN ? (trItem.feel_en || trItem.feel) : trItem.feel;
        tdv.appendChild(st);
        tdv.appendChild(desc);
        tiers.appendChild(tdv);
      }
      card.appendChild(tiers);

      var rl = doc.createElement("p");
      rl.className = "ruler-redline";
      rl.textContent = L.redlinePrefix + (IS_EN ? (m.redline_en || m.redline) : m.redline) + " ";
      if (m.chapter_url && isSafeHref(m.chapter_url)) {
        var a = doc.createElement("a");
        a.href = m.chapter_url;
        a.textContent = L.gotoChapter;
        rl.appendChild(a);
      }
      card.appendChild(rl);
      box.appendChild(card);
    }
  }

  /* ---------------- Tab 6: Sunsets, Changelog & Pinned Repos (Collapsible SHA) ---------------- */

  function mountReposAndLifecycleTab() {
    var panel = doc.querySelector('section[data-eco-panel="' + SIXTH_TAB_ID + '"]') || doc.getElementById(SIXTH_TAB_ID);
    if (!panel) return;

    /* 6A. API Sunset Countdown & Lifecycle Ledger (reuse existing #life-body inside Tab 6 if present) */
    var existingLifeInTab6 = doc.getElementById("life-body");
    var lifeBody = (existingLifeInTab6 && panel.contains(existingLifeInTab6)) ? existingLifeInTab6 : doc.getElementById("tab6-life-body");
    var lifeSection = doc.getElementById("eco-lifecycle-block");
    if (!lifeBody) {
      lifeSection = doc.createElement("div");
      lifeSection.id = "eco-lifecycle-block";
      var h2Life = doc.createElement("h2");
      h2Life.className = "eco-subsec-title";
      h2Life.textContent = L.lifeTitle + " (" + (data.cutoff_date || "2026-12-25") + ")";
      lifeSection.appendChild(h2Life);

      var lifeWrap = doc.createElement("div");
      lifeWrap.className = "table-wrap";
      lifeWrap.setAttribute("tabindex", "0");
      var lifeTbl = doc.createElement("table");
      lifeTbl.className = "eco-table";
      var lifeHead = doc.createElement("thead");
      var lhTr = doc.createElement("tr");
      (IS_EN ? ["Status / Countdown", "Provider & Endpoints", "Key Date", "Notes & Replacement"] : ["状态 / 倒计时", "厂商与 API 端点", "关键日期", "变更说明与替代方案"]).forEach(function (h) {
        var th = doc.createElement("th"); th.scope = "col"; th.textContent = h; lhTr.appendChild(th);
      });
      lifeHead.appendChild(lhTr);
      lifeBody = doc.createElement("tbody");
      lifeBody.id = "tab6-life-body";
      lifeTbl.appendChild(lifeHead);
      lifeTbl.appendChild(lifeBody);
      lifeWrap.appendChild(lifeTbl);
      lifeSection.appendChild(lifeWrap);
      panel.insertBefore(lifeSection, panel.firstChild);
    }
    if (lifeBody) {
      clear(lifeBody);
      var items = Array.isArray(data.api_lifecycle) ? data.api_lifecycle : [];
      var badgeText = IS_EN ? {
        shutdown: { txt: "Shutdown", cls: "eco-pill--red" },
        critical: { txt: "Critical", cls: "eco-pill--red" },
        warn: { txt: "Deprecated", cls: "eco-pill--yellow" },
        caution: { txt: "Caution", cls: "eco-pill--yellow" },
        active: { txt: "Active GA", cls: "eco-pill--green" }
      } : {
        shutdown: { txt: "已硬停服", cls: "eco-pill--red" },
        critical: { txt: "高危倒计时", cls: "eco-pill--red" },
        warn: { txt: "退市预警", cls: "eco-pill--yellow" },
        caution: { txt: "边界提醒", cls: "eco-pill--yellow" },
        active: { txt: "现役主力", cls: "eco-pill--green" }
      };
      for (var i = 0; i < items.length; i++) {
        var it = items[i];
        var tr = doc.createElement("tr");
        var tdSt = doc.createElement("td");
        var bm = badgeText[it.urgency] || badgeText.active;
        var sp = doc.createElement("span");
        sp.className = "eco-pill " + bm.cls;
        if (typeof it.days_left === "number") {
          sp.textContent = bm.txt + (IS_EN ? (" · " + it.days_left + "d left") : (" · 剩 " + it.days_left + " 天"));
        } else {
          sp.textContent = bm.txt;
        }
        tdSt.appendChild(sp);
        tr.appendChild(tdSt);

        var tdApi = doc.createElement("td");
        var strong = doc.createElement("strong");
        strong.textContent = it.provider + " · " + (it.apis || []).join(" / ");
        tdApi.appendChild(strong);
        tr.appendChild(tdApi);

        var tdDate = doc.createElement("td");
        tdDate.textContent = it.target_date || "—";
        tr.appendChild(tdDate);

        var tdNote = doc.createElement("td");
        tdNote.textContent = (it.note || "") + (it.replacement ? (IS_EN ? (" [Replacement: " + it.replacement + "]") : (" 【建议替代：" + it.replacement + "】")) : "");
        tr.appendChild(tdNote);
        lifeBody.appendChild(tr);
      }
    }

    /* 6B. Changelog & Errata Timeline (reuse #eco-changelog from v2 HTML if present) */
    var errataBlock = doc.getElementById("eco-changelog") || doc.getElementById("eco-changelog-block");
    var hasPresetChangelogHeading = Boolean(doc.getElementById("eco-changelog"));
    if (!errataBlock) {
      errataBlock = doc.createElement("div");
      errataBlock.id = "eco-changelog-block";
      if (lifeSection && lifeSection.parentNode) {
        lifeSection.parentNode.insertBefore(errataBlock, lifeSection.nextSibling);
      } else {
        panel.appendChild(errataBlock);
      }
    }
    clear(errataBlock);
    var editions = Array.isArray(data.changelog_errata) ? data.changelog_errata : [];
    if (editions.length) {
      if (!hasPresetChangelogHeading) {
        var h2Chg = doc.createElement("h2");
        h2Chg.className = "eco-subsec-title";
        h2Chg.textContent = L.changelogTitle;
        errataBlock.appendChild(h2Chg);
      }

      var chgBar = doc.createElement("div");
      chgBar.className = "wb-toolbar";
      var chgInput = doc.createElement("input");
      chgInput.id = "changelog-filter";
      chgInput.className = "wb-search";
      chgInput.type = "search";
      chgInput.placeholder = L.changelogFilterPh;
      chgBar.appendChild(chgInput);
      errataBlock.appendChild(chgBar);

      var chgList = doc.createElement("div");
      errataBlock.appendChild(chgList);

      function renderChangelog() {
        clear(chgList);
        var q = norm(chgInput.value);
        for (var e = 0; e < editions.length; e++) {
          var ed = editions[e];
          var filteredItems = (ed.items || []).filter(function (row) {
            return !q || norm(row.num + " " + row.location + " " + row.summary_zh + " " + row.check_en).indexOf(q) !== -1;
          });
          if (q && !filteredItems.length) continue;

          var det = doc.createElement("details");
          det.className = "eco-errata-details";
          det.open = e === 0 || Boolean(q);
          var sum = doc.createElement("summary");
          sum.textContent =
            ed.date + " · " + (IS_EN ? (ed.title_en || ed.title_zh) : (ed.title_zh || ed.title_en)) +
            " (" + filteredItems.length + (IS_EN ? " entries)" : " 条核对记录)");
          det.appendChild(sum);

          var pSum = doc.createElement("p");
          pSum.textContent = IS_EN ? (ed.summary_en || ed.summary_zh) : (ed.summary_zh || ed.summary_en);
          det.appendChild(pSum);

          if (filteredItems.length) {
            var wrap = doc.createElement("div");
            wrap.className = "table-wrap";
            var tbl = doc.createElement("table");
            tbl.className = "eco-table";
            var thd = doc.createElement("thead");
            var trh = doc.createElement("tr");
            (IS_EN ? ["#", "Location", "Correction / Note", "Verification"] : ["编号", "位置", "修订与复核说明", "核验口径"]).forEach(function (h) {
              var th = doc.createElement("th"); th.scope = "col"; th.textContent = h; trh.appendChild(th);
            });
            thd.appendChild(trh);
            var tbd = doc.createElement("tbody");
            for (var r = 0; r < filteredItems.length; r++) {
              var row = filteredItems[r];
              var tr = doc.createElement("tr");
              [row.num, row.location, IS_EN ? (row.check_en || row.summary_zh) : row.summary_zh, IS_EN ? row.summary_zh : row.check_en].forEach(function (cellVal) {
                var td = doc.createElement("td");
                td.textContent = cellVal || "—";
                tr.appendChild(td);
              });
              tbd.appendChild(tr);
            }
            tbl.appendChild(thd);
            tbl.appendChild(tbd);
            wrap.appendChild(tbl);
            det.appendChild(wrap);
          }
          chgList.appendChild(det);
        }
      }
      chgInput.addEventListener("input", renderChangelog);
      renderChangelog();
    }

    /* 6C. Pinned Repos with Collapsible SHA Column */
    var repoQ = doc.getElementById("repo-q");
    var repoCat = doc.getElementById("repo-cat");
    var repoTier = doc.getElementById("repo-tier");
    var repoStatus = doc.getElementById("repo-status");
    var repoBody = doc.getElementById("repo-body");
    if (!repoBody) return;

    var repoHeading = doc.getElementById("eco-repos-heading") || (HAS_OPS_PANEL ? doc.getElementById("tab-repos") : null);
    if (!repoHeading) {
      repoHeading = doc.createElement("h2");
      repoHeading.id = "eco-repos-heading";
      repoHeading.className = "eco-subsec-title";
      repoHeading.textContent = L.reposTitle;
      if (errataBlock && errataBlock.parentNode) {
        errataBlock.parentNode.insertBefore(repoHeading, errataBlock.nextSibling);
      }
    }

    var repoTable = repoBody.closest ? repoBody.closest("table") : null;
    if (repoTable) {
      var ths = repoTable.querySelectorAll("thead th");
      if (ths.length >= 5) {
        ths[4].setAttribute("data-sha-col", "1");
      }
      /* Default collapsed SHA column */
      repoTable.classList.add("eco-sha-hidden");
    }

    var shaToggleBtn = doc.getElementById("repo-sha-toggle");
    if (!shaToggleBtn && repoQ && repoQ.parentNode) {
      shaToggleBtn = doc.createElement("button");
      shaToggleBtn.id = "repo-sha-toggle";
      shaToggleBtn.type = "button";
      shaToggleBtn.className = "wb-chip";
      shaToggleBtn.setAttribute("aria-pressed", "false");
      shaToggleBtn.textContent = L.toggleShaShow;
      shaToggleBtn.addEventListener("click", function () {
        if (!repoTable) return;
        var hidden = repoTable.classList.toggle("eco-sha-hidden");
        shaToggleBtn.setAttribute("aria-pressed", hidden ? "false" : "true");
        shaToggleBtn.classList.toggle("is-active", !hidden);
        shaToggleBtn.textContent = hidden ? L.toggleShaShow : L.toggleShaHide;
      });
      repoQ.parentNode.appendChild(shaToggleBtn);
    }

    var TIER_META = IS_EN ? {
      permissive: { label: "Permissive", cls: "eco-pill--green" },
      weak_copyleft: { label: "Weak Copyleft", cls: "eco-pill--yellow" },
      community_threshold: { label: "Threshold / Community", cls: "eco-pill--yellow" },
      strong_copyleft: { label: "Strong Copyleft GPL", cls: "eco-pill--red" },
      non_commercial_research: { label: "Non-Commercial Only", cls: "eco-pill--red" }
    } : {
      permissive: { label: "宽松商用", cls: "eco-pill--green" },
      weak_copyleft: { label: "弱著佐权", cls: "eco-pill--yellow" },
      community_threshold: { label: "营收门槛", cls: "eco-pill--yellow" },
      strong_copyleft: { label: "强著佐权 GPL/AGPL", cls: "eco-pill--red" },
      non_commercial_research: { label: "仅限非商研究", cls: "eco-pill--red" }
    };

    if (repoCat && repoCat.options.length <= 1) {
      var cats = Array.isArray(data.repo_categories) ? data.repo_categories : [];
      for (var c = 0; c < cats.length; c++) {
        var opt = doc.createElement("option");
        opt.value = cats[c].label;
        opt.textContent = cats[c].label + " (" + cats[c].count + ")";
        repoCat.appendChild(opt);
      }
    }

    function renderRepos() {
      clear(repoBody);
      var repos = Array.isArray(data.repos) ? data.repos : [];
      var q = norm(repoQ ? repoQ.value : "");
      var cat = repoCat ? repoCat.value : "ALL";
      var tier = repoTier ? repoTier.value : "ALL";
      var hits = [];
      for (var i = 0; i < repos.length; i++) {
        var r = repos[i];
        if (cat !== "ALL" && r.cat_label !== cat) continue;
        if (tier !== "ALL" && r.license_tier !== tier) continue;
        if (q) {
          var blob = norm(r.id + " " + r.name + " " + r.org + " " + r.cat_label + " " + r.code_license + " " + r.weight_license + " " + r.capabilities + " " + r.notes);
          if (blob.indexOf(q) === -1) continue;
        }
        hits.push(r);
      }
      if (repoStatus) {
        var statusTxt = L.repoStatus(hits.length, repos.length, data.cutoff_date || "2026-12-25");
        if (q && Array.isArray(data.extended_catalog) && data.extended_catalog.length) {
          var extMatches = filterExtendedCatalog(data.extended_catalog, q, "ALL");
          if (extMatches.length) {
            statusTxt += L.repoExtHint(extMatches.length);
          }
        }
        repoStatus.textContent = statusTxt;
      }
      for (var k = 0; k < hits.length; k++) {
        var item = hits[k];
        var tr = doc.createElement("tr");

        var tdId = doc.createElement("td");
        var codeId = doc.createElement("code");
        codeId.textContent = item.id;
        tdId.appendChild(codeId);
        tr.appendChild(tdId);

        var tdName = doc.createElement("td");
        if (item.url && /^https?:\/\//i.test(item.url) && isSafeHref(item.url)) {
          var a = doc.createElement("a");
          a.href = item.url;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          a.textContent = item.name;
          tdName.appendChild(a);
        } else {
          tdName.textContent = item.name;
        }
        if (item.org) {
          var orgDiv = doc.createElement("div");
          orgDiv.className = "gl-en";
          orgDiv.textContent = item.org + " · " + item.cat_code;
          tdName.appendChild(orgDiv);
        }
        tr.appendChild(tdName);

        var tdLic = doc.createElement("td");
        var tm = TIER_META[item.license_tier] || { label: item.license_tier, cls: "eco-pill--blue" };
        var pill = doc.createElement("span");
        pill.className = "eco-pill " + tm.cls;
        pill.textContent = tm.label;
        tdLic.appendChild(pill);
        var licText = doc.createElement("div");
        licText.className = "gl-en";
        licText.textContent = (IS_EN ? "Code: " : "代码: ") + item.code_license + (IS_EN ? " | Weights: " : " | 权重: ") + item.weight_license;
        tdLic.appendChild(licText);
        tr.appendChild(tdLic);

        var tdCap = doc.createElement("td");
        tdCap.textContent = item.capabilities + (item.notes ? (IS_EN ? (" (Note: " + item.notes + ")") : ("（备注：" + item.notes + "）")) : "");
        tr.appendChild(tdCap);

        var tdSha = doc.createElement("td");
        tdSha.setAttribute("data-sha-col", "1");
        var shaCode = doc.createElement("code");
        shaCode.textContent = item.sha_short || "—";
        tdSha.appendChild(shaCode);
        if (item.verified_date) {
          var vDiv = doc.createElement("div");
          vDiv.className = "gl-en";
          vDiv.textContent = item.verified_date;
          tdSha.appendChild(vDiv);
        }
        tr.appendChild(tdSha);

        repoBody.appendChild(tr);
      }
    }

    if (repoQ) repoQ.addEventListener("input", renderRepos);
    if (repoCat) repoCat.addEventListener("change", renderRepos);
    if (repoTier) repoTier.addEventListener("change", renderRepos);
    renderRepos();

    /* 6D. Extended Book-Wide Model, Framework & Benchmark Catalog (HB-06 §2.3, separate from pinned repos) */
    var extItems = Array.isArray(data.extended_catalog) ? data.extended_catalog : [];
    if (extItems.length) {
      var existingExt = doc.getElementById("eco-extended-block");
      if (existingExt && existingExt.parentNode) existingExt.parentNode.removeChild(existingExt);

      var extBlock = doc.createElement("div");
      extBlock.id = "eco-extended-block";

      var extH2 = doc.createElement("h2");
      extH2.id = "eco-extended-heading";
      extH2.className = "eco-subsec-title";
      extH2.textContent = L.extTitle;
      extBlock.appendChild(extH2);

      var extIntro = doc.createElement("p");
      extIntro.textContent = L.extIntro;
      extBlock.appendChild(extIntro);

      var extToolbar = doc.createElement("div");
      extToolbar.className = "wb-toolbar";
      var extQ = doc.createElement("input");
      extQ.id = "ext-q";
      extQ.className = "wb-search";
      extQ.type = "search";
      extQ.autocomplete = "off";
      extQ.placeholder = L.extFilterPh;
      extToolbar.appendChild(extQ);

      var extCh = doc.createElement("select");
      extCh.id = "ext-ch";
      extCh.className = "wb-select";
      var allChOpt = doc.createElement("option");
      allChOpt.value = "ALL";
      allChOpt.textContent = L.extAllChapters;
      extCh.appendChild(allChOpt);
      var chSet = {};
      var chList = [];
      for (var ei = 0; ei < extItems.length; ei++) {
        var chMatches = String(extItems[ei].chapter || "").match(/Ch\d{2}/g) || [];
        for (var cm = 0; cm < chMatches.length; cm++) {
          if (!chSet[chMatches[cm]]) {
            chSet[chMatches[cm]] = true;
            chList.push(chMatches[cm]);
          }
        }
      }
      chList.sort();
      for (var ci = 0; ci < chList.length; ci++) {
        var cOpt = doc.createElement("option");
        cOpt.value = chList[ci];
        cOpt.textContent = chList[ci];
        extCh.appendChild(cOpt);
      }
      extToolbar.appendChild(extCh);
      extBlock.appendChild(extToolbar);

      var extStatus = doc.createElement("div");
      extStatus.id = "ext-status";
      extStatus.className = "wb-status";
      extStatus.setAttribute("aria-live", "polite");
      extBlock.appendChild(extStatus);

      var extWrap = doc.createElement("div");
      extWrap.className = "table-wrap";
      extWrap.setAttribute("tabindex", "0");
      extWrap.setAttribute("role", "region");
      extWrap.setAttribute("aria-label", L.extTitle);
      var extTbl = doc.createElement("table");
      extTbl.className = "eco-table";
      var extHead = doc.createElement("thead");
      var extTrH = doc.createElement("tr");
      L.extCols.forEach(function (colTitle) {
        var th = doc.createElement("th");
        th.scope = "col";
        th.textContent = colTitle;
        extTrH.appendChild(th);
      });
      extHead.appendChild(extTrH);
      var extBody = doc.createElement("tbody");
      extBody.id = "ext-body";
      extTbl.appendChild(extHead);
      extTbl.appendChild(extBody);
      extWrap.appendChild(extTbl);
      extBlock.appendChild(extWrap);
      panel.appendChild(extBlock);

      function renderExtended(overrideQ) {
        clear(extBody);
        var activeQ = overrideQ !== undefined ? overrideQ : (extQ.value || (repoQ ? repoQ.value : ""));
        var hits = filterExtendedCatalog(extItems, activeQ, extCh.value);
        extStatus.textContent = L.extStatusText(hits.length, extItems.length);
        for (var i = 0; i < hits.length; i++) {
          var item = hits[i];
          var tr = doc.createElement("tr");

          var tdId = doc.createElement("td");
          var codeId = doc.createElement("code");
          codeId.textContent = item.id;
          tdId.appendChild(codeId);
          tr.appendChild(tdId);

          var tdName = doc.createElement("td");
          var strong = doc.createElement("strong");
          strong.textContent = item.name;
          tdName.appendChild(strong);
          tr.appendChild(tdName);

          var tdCh = doc.createElement("td");
          var chCode = doc.createElement("code");
          chCode.textContent = item.chapter;
          tdCh.appendChild(chCode);
          tr.appendChild(tdCh);

          var tdCat = doc.createElement("td");
          tdCat.textContent = IS_EN ? (item.category_en || item.category_zh) : (item.category_zh || item.category_en);
          tr.appendChild(tdCat);

          var tdSrc = doc.createElement("td");
          tdSrc.textContent = IS_EN ? (item.source_en || item.source_zh) : (item.source_zh || item.source_en);
          tr.appendChild(tdSrc);

          var tdLic = doc.createElement("td");
          tdLic.textContent = IS_EN ? (item.license_en || item.license_zh) : (item.license_zh || item.license_en);
          tr.appendChild(tdLic);

          var tdSum = doc.createElement("td");
          tdSum.textContent = IS_EN ? (item.summary_en || item.summary_zh) : (item.summary_zh || item.summary_en);
          tr.appendChild(tdSum);

          extBody.appendChild(tr);
        }
      }

      extQ.addEventListener("input", function () { renderExtended(extQ.value); });
      extCh.addEventListener("change", function () { renderExtended(extQ.value || (repoQ ? repoQ.value : "")); });
      if (repoQ) {
        repoQ.addEventListener("input", function () {
          if (!extQ.value) renderExtended(repoQ.value);
        });
      }
      renderExtended("");
    }
  }

  /* ---------------- Optional Tab 3b: Datasets & Benchmarks Search (v3.0 SSOT) ---------------- */

  function mountDatasetsTab() {
    if (!HAS_DATASETS_TAB) return;
    var panel = doc.getElementById("tab-datasets");
    if (!panel) return;
    clear(panel);

    var dsList = DS_ITEMS;
    var dsBundle = data.datasets_benchmarks && !Array.isArray(data.datasets_benchmarks) && typeof data.datasets_benchmarks === "object"
      ? data.datasets_benchmarks
      : null;
    var dsCounts = dsBundle && dsBundle.counts && typeof dsBundle.counts === "object" ? dsBundle.counts : {};
    var totalActive = dsList.length;
    var corpActive = Number(dsCounts.corpora_active || DS_CORPORA_COUNT);
    var benchActive = Number(dsCounts.benchmarks_active || DS_BENCHMARKS_COUNT);
    var tombCount = Number(dsCounts.tombstone_count !== undefined ? dsCounts.tombstone_count : ((dsBundle && Array.isArray(dsBundle.tombstones)) ? dsBundle.tombstones.length : 0));

    var h2 = doc.createElement("h2");
    h2.className = "eco-subsec-title";
    h2.textContent = L.dsTitle + (IS_EN
      ? (" (" + totalActive + ": " + corpActive + " corpora + " + benchActive + " benchmarks)")
      : ("（" + totalActive + " 项：" + corpActive + " 语料 + " + benchActive + " 基准）"));
    panel.appendChild(h2);

    var introP = doc.createElement("p");
    introP.className = "ds-intro";
    introP.textContent = L.dsSubtitle(totalActive, corpActive, benchActive, tombCount);
    panel.appendChild(introP);

    var typePills = doc.createElement("div");
    typePills.className = "ds-type-pills";
    typePills.setAttribute("role", "group");
    typePills.setAttribute("aria-label", IS_EN ? "Filter by catalog type" : "按类型切换");

    var tb = doc.createElement("div");
    tb.className = "wb-toolbar";

    var dsSearch = doc.createElement("input");
    dsSearch.id = "ds-q";
    dsSearch.className = "wb-search";
    dsSearch.type = "search";
    dsSearch.autocomplete = "off";
    dsSearch.spellcheck = false;
    dsSearch.placeholder = L.dsSearchPh;
    dsSearch.setAttribute("aria-label", L.dsTitle);
    tb.appendChild(dsSearch);

    var dsType = doc.createElement("select");
    dsType.id = "ds-type";
    dsType.className = "wb-select";
    dsType.setAttribute("aria-label", IS_EN ? "Catalog type" : "条目类型");
    L.dsTypes.forEach(function (pair) {
      var o = doc.createElement("option");
      o.value = pair[0];
      o.textContent = pair[1];
      dsType.appendChild(o);
    });
    tb.appendChild(dsType);

    var pillButtons = [];
    L.dsTypes.forEach(function (pair) {
      var btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "wb-chip" + (pair[0] === "ALL" ? " is-active" : "");
      btn.setAttribute("data-ds-type", pair[0]);
      btn.setAttribute("aria-pressed", pair[0] === "ALL" ? "true" : "false");
      btn.textContent = pair[1];
      btn.addEventListener("click", function () {
        dsType.value = pair[0];
        syncTypePills();
        renderDatasets();
      });
      pillButtons.push(btn);
      typePills.appendChild(btn);
    });

    function syncTypePills() {
      var cur = dsType.value;
      for (var pi = 0; pi < pillButtons.length; pi++) {
        var active = pillButtons[pi].getAttribute("data-ds-type") === cur;
        pillButtons[pi].classList.toggle("is-active", active);
        pillButtons[pi].setAttribute("aria-pressed", active ? "true" : "false");
      }
    }

    var dsTrack = doc.createElement("select");
    dsTrack.id = "ds-track";
    dsTrack.className = "wb-select";
    dsTrack.setAttribute("aria-label", L.dsAllTracks);
    var allTr = doc.createElement("option");
    allTr.value = "ALL";
    allTr.textContent = L.dsAllTracks;
    dsTrack.appendChild(allTr);

    var bundleTracks = dsBundle && Array.isArray(dsBundle.tracks) && dsBundle.tracks.length ? dsBundle.tracks : null;
    if (bundleTracks) {
      for (var bt = 0; bt < bundleTracks.length; bt++) {
        var trMeta = bundleTracks[bt];
        if (!trMeta || !trMeta.id) continue;
        var optT = doc.createElement("option");
        optT.value = trMeta.id;
        var lblTxt = trMeta.label || (DATASET_TRACK_LABELS[trMeta.id] ? (IS_EN ? DATASET_TRACK_LABELS[trMeta.id].en : DATASET_TRACK_LABELS[trMeta.id].zh) : trMeta.id);
        optT.textContent = lblTxt + (typeof trMeta.total === "number" ? (" (" + trMeta.total + ")") : "");
        dsTrack.appendChild(optT);
      }
    } else {
      var trackCountsMap = Object.create(null);
      for (var ti = 0; ti < dsList.length; ti++) {
        var normTid = String(dsList[ti].track_id || normalizeDatasetTrackId(dsList[ti].track || dsList[ti].domain || "")).trim();
        if (normTid) trackCountsMap[normTid] = (trackCountsMap[normTid] || 0) + 1;
      }
      ["track_1", "track_2", "track_3", "track_4", "track_5", "track_6", "track_7"].forEach(function (tid) {
        if (trackCountsMap[tid]) {
          var optF = doc.createElement("option");
          optF.value = tid;
          var fallbackLbl = DATASET_TRACK_LABELS[tid] ? (IS_EN ? DATASET_TRACK_LABELS[tid].en : DATASET_TRACK_LABELS[tid].zh) : tid;
          optF.textContent = fallbackLbl + " (" + trackCountsMap[tid] + ")";
          dsTrack.appendChild(optF);
        }
      });
    }
    tb.appendChild(dsTrack);

    var dsLic = doc.createElement("select");
    dsLic.id = "ds-lic";
    dsLic.className = "wb-select";
    dsLic.setAttribute("aria-label", IS_EN ? "License traffic light" : "许可红绿灯");
    L.dsLicenses.forEach(function (pair) {
      var o = doc.createElement("option");
      o.value = pair[0];
      o.textContent = pair[1];
      dsLic.appendChild(o);
    });
    tb.appendChild(dsLic);

    var dsResetBtn = doc.createElement("button");
    dsResetBtn.type = "button";
    dsResetBtn.id = "ds-reset";
    dsResetBtn.className = "eco-mini-btn";
    dsResetBtn.textContent = L.dsResetBtn;
    dsResetBtn.addEventListener("click", function () {
      dsSearch.value = "";
      dsType.value = "ALL";
      dsTrack.value = "ALL";
      dsLic.value = "ALL";
      syncTypePills();
      renderDatasets();
    });
    tb.appendChild(dsResetBtn);

    panel.appendChild(typePills);
    panel.appendChild(tb);

    var dsTombstone = doc.createElement("div");
    dsTombstone.id = "ds-tombstone-alert";
    dsTombstone.className = "eco-workload-bar";
    dsTombstone.setAttribute("role", "status");
    dsTombstone.hidden = true;
    panel.appendChild(dsTombstone);

    var dsStatus = doc.createElement("div");
    dsStatus.id = "ds-status";
    dsStatus.className = "wb-status";
    dsStatus.setAttribute("aria-live", "polite");
    panel.appendChild(dsStatus);

    var wrap = doc.createElement("div");
    wrap.className = "table-wrap";
    wrap.setAttribute("tabindex", "0");
    wrap.setAttribute("role", "region");
    wrap.setAttribute("aria-label", L.dsTitle);
    var tbl = doc.createElement("table");
    tbl.className = "eco-table";
    var thead = doc.createElement("thead");
    var trh = doc.createElement("tr");
    L.dsCols.forEach(function (col) {
      var th = doc.createElement("th");
      th.scope = "col";
      th.textContent = col;
      trh.appendChild(th);
    });
    thead.appendChild(trh);
    var tbody = doc.createElement("tbody");
    tbody.id = "ds-body";
    tbl.appendChild(thead);
    tbl.appendChild(tbody);
    wrap.appendChild(tbl);
    panel.appendChild(wrap);

    function renderDatasets() {
      clear(tbody);
      var q = norm(dsSearch.value);
      var hits = filterDatasetsBenchmarks(dsList, {
        query: dsSearch.value,
        type: dsType.value,
        track: dsTrack.value,
        license: dsLic.value
      });
      var corpShown = 0;
      var benchShown = 0;
      for (var hc = 0; hc < hits.length; hc++) {
        var hk = norm(hits[hc].type || hits[hc].kind || (String(hits[hc].id || "").toUpperCase().indexOf("B") === 0 ? "benchmark" : "corpus"));
        if (hk === "benchmark") benchShown++;
        else corpShown++;
      }
      dsStatus.textContent = L.dsStatus(hits.length, dsList.length, corpShown, benchShown);

      var tombRecords = (dsBundle && dsBundle.tombstone_records && typeof dsBundle.tombstone_records === "object")
        ? dsBundle.tombstone_records
        : null;
      var legacyTombObj = data.datasets_tombstones && !Array.isArray(data.datasets_tombstones) && typeof data.datasets_tombstones === "object"
        ? data.datasets_tombstones
        : null;
      var tombstoneIds = [];
      var seenTomb = Object.create(null);
      function pushTombId(rawId) {
        var up = String(rawId || "").trim().toUpperCase();
        if (up && !seenTomb[up]) {
          seenTomb[up] = true;
          tombstoneIds.push(up);
        }
      }
      if (dsBundle && Array.isArray(dsBundle.tombstones)) {
        for (var ti2 = 0; ti2 < dsBundle.tombstones.length; ti2++) pushTombId(dsBundle.tombstones[ti2]);
      }
      if (tombRecords) Object.keys(tombRecords).forEach(pushTombId);
      if (Array.isArray(data.datasets_tombstones)) {
        for (var ti3 = 0; ti3 < data.datasets_tombstones.length; ti3++) pushTombId(data.datasets_tombstones[ti3]);
      } else if (legacyTombObj) {
        Object.keys(legacyTombObj).forEach(pushTombId);
      }
      pushTombId("B46");

      var matchedTomb = "";
      if (q) {
        for (var tm = 0; tm < tombstoneIds.length; tm++) {
          var tIdKey = tombstoneIds[tm];
          var tRecProbe = tombRecords && tombRecords[tIdKey];
          var tNameProbe = tRecProbe && tRecProbe.name ? norm(tRecProbe.name) : "";
          if (q.indexOf(tIdKey.toLowerCase()) !== -1 || (tNameProbe && q.length >= 4 && tNameProbe.indexOf(q) !== -1)) {
            matchedTomb = tIdKey;
            break;
          }
        }
      }
      if (matchedTomb) {
        var recEntry = (tombRecords && tombRecords[matchedTomb]) || (legacyTombObj && legacyTombObj[matchedTomb]);
        var customMsg = "";
        if (recEntry && typeof recEntry === "object") {
          var rText = IS_EN
            ? (recEntry.reason_en || recEntry.note_en || recEntry.note || "")
            : (recEntry.reason_zh || recEntry.note_zh || recEntry.reason_en || recEntry.note || "");
          if (rText) {
            customMsg = (IS_EN
              ? ("Tombstoned slot " + matchedTomb + (recEntry.name ? " (" + recEntry.name + ")" : "") + ": ")
              : ("墓碑槽位 " + matchedTomb + (recEntry.name ? "（" + recEntry.name + "）" : "") + "：")) + String(rText);
          }
        } else if (typeof recEntry === "string") {
          customMsg = recEntry;
        }
        dsTombstone.textContent = customMsg || L.dsB46Tombstone;
        dsTombstone.hidden = false;
      } else {
        dsTombstone.hidden = true;
      }

      if (!hits.length) {
        var emptyTr = doc.createElement("tr");
        var emptyTd = doc.createElement("td");
        emptyTd.colSpan = L.dsCols.length;
        emptyTd.className = "gl-en";
        emptyTd.textContent = L.dsEmptyHint;
        emptyTr.appendChild(emptyTd);
        tbody.appendChild(emptyTr);
        return;
      }

      var frag = doc.createDocumentFragment();
      for (var i = 0; i < hits.length; i++) {
        var it = hits[i];
        var tr = doc.createElement("tr");

        var tdId = doc.createElement("td");
        var codeId = doc.createElement("code");
        codeId.textContent = it.id || "—";
        tdId.appendChild(codeId);
        if (it.source_url && /^https?:\/\//i.test(it.source_url) && isSafeHref(it.source_url)) {
          var srcA = doc.createElement("a");
          srcA.href = it.source_url;
          srcA.target = "_blank";
          srcA.rel = "noopener noreferrer";
          srcA.className = "gl-en";
          srcA.style.display = "block";
          srcA.title = String(it.name || it.id || "");
          srcA.textContent = IS_EN ? "Source ↗" : "一手源 ↗";
          tdId.appendChild(srcA);
        }
        tr.appendChild(tdId);

        var tdType = doc.createElement("td");
        var itType = norm(it.type || it.kind || (String(it.id || "").toUpperCase().indexOf("B") === 0 ? "benchmark" : "corpus"));
        var typeBadge = doc.createElement("span");
        typeBadge.className = "eco-pill " + (itType === "benchmark" ? "eco-pill--blue" : "eco-pill--green");
        typeBadge.textContent = itType === "benchmark" ? (IS_EN ? "Benchmark" : "基准") : (IS_EN ? "Corpus" : "语料");
        tdType.appendChild(typeBadge);
        if (it.book_featured) {
          var featDiv = doc.createElement("div");
          featDiv.className = "gl-en";
          featDiv.textContent = IS_EN ? "Core Book" : "正文精选";
          tdType.appendChild(featDiv);
        }
        tr.appendChild(tdType);

        var tdName = doc.createElement("td");
        var strong = doc.createElement("strong");
        strong.textContent = IS_EN ? (it.name_en || it.name || it.name_zh || "") : (it.name_zh || it.name || it.name_en || "");
        tdName.appendChild(strong);
        var descTxt = IS_EN
          ? (it.finding_en || it.plain_en || it.desc_en || it.summary_en || "")
          : (it.finding_zh || it.plain_zh || it.desc_zh || it.summary_zh || "");
        if (descTxt) {
          var dDiv = doc.createElement("div");
          dDiv.className = "gl-en";
          dDiv.textContent = descTxt;
          tdName.appendChild(dDiv);
        }
        if (Array.isArray(it.eval_recipes) && it.eval_recipes.length) {
          var recWrap = doc.createElement("div");
          for (var ri = 0; ri < it.eval_recipes.length; ri++) {
            var rSpan = doc.createElement("span");
            rSpan.className = "ds-recipe-badge";
            rSpan.textContent = "CLI " + String(it.eval_recipes[ri]);
            recWrap.appendChild(rSpan);
          }
          tdName.appendChild(recWrap);
        }
        tr.appendChild(tdName);

        var tdMeta = doc.createElement("td");
        var arxivVal = String(it.arxiv_id || it.arxiv || "").trim();
        var metaParts = [it.task || "", it.languages || "", it.scale || "", arxivVal ? ("arXiv:" + arxivVal) : ""].filter(Boolean);
        tdMeta.textContent = metaParts.join(" · ") || "—";
        tr.appendChild(tdMeta);

        var tdTr = doc.createElement("td");
        var canonTid = String(it.track_id || normalizeDatasetTrackId(it.track || it.domain || ""));
        var trDisplay = it.track_label || (DATASET_TRACK_LABELS[canonTid] ? (IS_EN ? DATASET_TRACK_LABELS[canonTid].en : DATASET_TRACK_LABELS[canonTid].zh) : (it.track || it.domain || "—"));
        tdTr.textContent = trDisplay;
        tr.appendChild(tdTr);

        var tdLic = doc.createElement("td");
        var lLight = norm(it.license_light || it.license_traffic_light || it.light || "yellow");
        var pill = doc.createElement("span");
        pill.className = "eco-pill eco-pill--" + (lLight === "green" ? "green" : (lLight === "red" ? "red" : "yellow"));
        pill.textContent = it.license || (lLight === "green" ? (IS_EN ? "Green" : "绿灯") : (lLight === "red" ? (IS_EN ? "Red" : "红灯") : (IS_EN ? "Yellow" : "黄灯")));
        tdLic.appendChild(pill);
        tr.appendChild(tdLic);

        var tdCh = doc.createElement("td");
        var chHref = resolveDynamicLinkHref(
          { chapter_key: it.chapter_key || "", href: it.chapter_href || "" },
          data.chapter_links,
          ASSET_PREFIX,
          REPO_PREFIX,
          IS_EN
        );
        if (chHref && isSafeHref(chHref)) {
          var a = doc.createElement("a");
          a.href = chHref;
          a.textContent = it.chapter_ref || L.gotoChapter;
          tdCh.appendChild(a);
        } else {
          tdCh.textContent = it.chapter_ref || "—";
        }
        tr.appendChild(tdCh);

        frag.appendChild(tr);
      }
      tbody.appendChild(frag);
    }

    dsSearch.addEventListener("input", renderDatasets);
    dsType.addEventListener("change", function () { syncTypePills(); renderDatasets(); });
    dsTrack.addEventListener("change", renderDatasets);
    dsLic.addEventListener("change", renderDatasets);
    renderDatasets();
  }

  /* ---------------- Initialize All Tabs & Hash/Query Routing ---------------- */

  mountWizardTab();
  mountPricingTab();
  mountSotaTab();
  mountDatasetsTab();
  mountLicenseTab();
  mountMetricsTab();
  mountReposAndLifecycleTab();

  function syncTabFromLocation() {
    var rawHash = root.location ? root.location.hash : "";
    var hashTab = resolveTabAlias(rawHash, HAS_OPS_PANEL);
    if (hashTab) {
      activateTab(hashTab, false);
      if (HAS_OPS_PANEL && norm(rawHash) === "#tab-repos") {
        var repoAnchor = doc.getElementById("tab-repos");
        if (repoAnchor && typeof repoAnchor.scrollIntoView === "function") {
          setTimeout(function () { repoAnchor.scrollIntoView({ behavior: "smooth", block: "start" }); }, 0);
        }
      }
      return;
    }
    try {
      var qs = root.location && root.location.search ? new URLSearchParams(root.location.search) : null;
      var qTab = qs ? resolveTabAlias(qs.get("tab") || "", HAS_OPS_PANEL) : "";
      if (qTab) {
        activateTab(qTab, false);
        return;
      }
    } catch (_e) {}
    activateTab("tab-wizard", false);
  }

  root.addEventListener("hashchange", syncTabFromLocation);
  syncTabFromLocation();
})(typeof globalThis !== "undefined" ? globalThis : window);
