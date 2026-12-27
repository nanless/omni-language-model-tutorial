# Handbook 06: Evaluation Methodology, Single-Source Leaderboards & Four-Layer License Ledger (HB-06)

🌐 [简体中文](../research/06_benchmarks_errata_and_licenses.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Read this alongside Chapter 15 when designing paper baselines, vetting commercial open-source licenses, or auditing dataset compliance.
> - **What you gain**: Identify unsaturated benchmarks and commercially clean models across six tracks, apply anti-drift evaluation rules, and audit `L01`–`L29` license traps.
> - **10-minute minimal path**: Scan the three quick-reference tables in §0 for initial screening, then open the interactive **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html)** to filter all 88 datasets, 88 benchmarks, 7 SOTA matrices, and three-track costs.
> - **What to skip first**: If you are just starting with waveforms, codecs, or inference scripts, start with `HB-05` (12 micro-toys) or `HB-01`/`HB-02` and return before model selection.

> **Single-Source Architecture (Information cutoff: 2026-12-25)**: Rather than duplicating fast-aging pricing tables and 176-row corpus lists in Markdown, this handbook focuses on **evaluation methodology, saturated-baseline warnings, anti-drift guardrails, and the `L01`–`L29` four-layer open-source license ledger**. All dynamic tables render automatically from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and [`SOURCES.lock.json`](../SOURCES.lock.json) in the interactive **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html)**. Maintainer CI rules (the 21 banned arXiv IDs and citation errata) live exclusively in **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md)**.
>
> **Evidence Scope**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`** and **`[B-Official Docs & Paper]`**. Always verify split names, text normalizers, and hardware concurrency before citing benchmark numbers.

---

## 0. Quick Reference: Tasks, Benchmarks & Commercial Boundaries (`2026-12-25`)

Pick the shortest route for your immediate task:

- **Paper evaluation**: Lock unsaturated benchmarks in §0.1, review the seven saturated baselines in §1.2, and pull apples-to-apples rows from the [Ecosystem Dashboard](../../../../site_en/ecosystem.html) ([`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json)).
- **Commercial sign-off**: Filter red-light NC/GPL items with §0.3, check every dependency against `L01`–`L29` in §3.3, and shortlist clean corpora from §0.2.
- **Citation audit or repo maintenance**: Open [`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md) and [`docs/source-authority.md`](../../../../docs/source-authority.md#english).

### 0.1 Six-Track Benchmark & Model Selector (Synced with `2026-12.json`)

| Track | Primary Unsaturated Benchmarks | Commercially Clean Open Baselines (Apache-2.0 / MIT / CC-BY) | Closed Reference Ceiling | First Pitfall to Avoid |
| :--- | :--- | :--- | :--- | :--- |
| **ASR** | Open ASR (2026 9-set w/ `URGENT24`) + 4-set ZH | `Cohere Transcribe 2`, `Granite 5.0 TurboCTC`, `Qwen3-ASR-1.7B`, `Parakeet-TDT v2/v3` | `Voxtral 3.1` / `Scribe v3` | Keep classic 8-set, 7-set, and 2026 9-set strictly separate |
| **Zero-Shot TTS** | `Seed-TTS-Eval` + `CV3-Eval` + `TTSDS2` | `Qwen3-TTS-12Hz-1.7B`, `CosyVoice 3`, `Kokoro-82M` | `MiniMax Speech 2.6` / `Eleven v4` | Avoid original Emilia NC weights (`L05`); report `SIM-o` only |
| **Neural Codecs** | `LibriSpeech test-clean` + `MUSHRA` | `MOSS-Audio-Tokenizer`, `Qwen-TTS-12Hz`, `Mimi`, `NeuCodec` | — | Match exact bitrate and strict causal delay (e.g., 80 ms) |
| **Understanding / Reasoning** | `MMAU-Pro` + `MMAR` + `HalluAudio` | `Qwen3-Omni-30B-A3B`, `Fun-Audio-Chat-30B-A3B`, `MiniCPM-o 4.5` | `Qwen3.5-Omni-Plus` / `Gemini 3.1 Pro` | Pin `MMAU v05.15.25` and run text-only ablations |
| **Full-Duplex / Agent** | `Full-Duplex-Bench v3` + $\tau^3$-Voice | `MiniCPM-o 4.5` + `Pipecat` + `Silero VAD v5` + `Smart-Turn v3` | `gpt-live-1.2` / `gemini-live-1 & duplex-1` / `Meta Muse` / `Ava Zero` | Separate `user_sim_v1.1` vs. `v1.0` and report argument-fill scores |
| **AV / Enhancement** | `WorldSense` + `Daily-Omni` + `URGENT 2026` | `Qwen3-Omni`, `UniPASE` (SE), `AudioSeal`/`WavMark` (MIT watermarks) | `Gemini 3.1 Pro` / `SeedRealtime` | Separate `Video-MME` `w/ audio`, `w/o sub`, and `w/ sub` |

### 0.2 Top-10 Commercially Clean Corpora & Top-10 Unsaturated Benchmarks

| ID | Top-10 Commercially Clean Corpora (All 88 in Dashboard) | ID | Top-10 Essential Unsaturated Benchmarks (All 88 in Dashboard) |
| :--- | :--- | :--- | :--- |
| `D01` / `D03` | **YODAS v3** (1.1M h 48 kHz CC-BY-3.0) & **Granary** (ASR ~643k h / AST ~351k h, non-additive, CC-BY) | `B50` / `B67` | **Open ASR 9-set (w/ `URGENT24`)** & **URGENT 2026 SE Challenge** (replaces VoiceBank) |
| `D07` / `D11` | **LibriHeavy** (50k h punctuated CC-BY-4.0) & **Common Voice v28.0** (296 langs, 42,540 h, CC0) | `B02` / `B03` | **MMAU-Pro** (49 skills) & **MMAR** (four-tier acoustic reasoning, anti-saturation) |
| `D15` / `D24` | **AISHELL-1** (Apache-2.0 Mandarin) & **LibriTTS-R/P** (24 kHz CC-BY-4.0 clean TTS) | `B06` / `B07` | **HalluAudio** (tri-modal hallucination) & **VoiceGiraffe** (113 h hour-scale audio) |
| `D21` / `D40` | **Emilia-YODAS** (114k h CC-BY-4.0; isolate original Emilia) & **DuplexChat** (415k h MIT manifest, no audio) | `B10` / `B38` | **Audio MultiChallenge** (multi-turn spoken memory) & **Full-Duplex-Bench v3** (barge-in + tools) |
| `D51` / `D57` | **UltraVoice** (830 h MIT expressive dialogue) & **FSD50K** (self-hosted events; filter NC clips per item) | `B44` / `B61` | **$\tau^3$-Voice** (enterprise policy compliance) & **TTSDS2** (5-axis dist $\rho=0.67$, plus `B71` ASVspoof 5) |

> **Effective-Hours Caution**: Nominal hours rarely equal trainable audio hours. Roughly `67.9%` of Common Voice is validated, and DuplexChat's `415k h` MIT manifest ships URLs without audio files—verify source rights before downloading.

### 0.3 Commercial Compliance Traffic-Light Checklist (Code × Weights × Data × Dependencies)

> **Four-Layer Rule**: A root `MIT` or `Apache-2.0` badge covers code only. Commercial sign-off requires auditing all four layers (full `L01`–`L29` ledger in §3.3):
>
> - **Green Light (Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0)**: `Qwen3-ASR-1.7B`, `Parakeet-TDT v2/v3`, `Canary-Qwen-2.5B`, `Cohere Transcribe 2`, `Granite 5.0 TurboCTC`, `Qwen3-TTS-12Hz`, `CosyVoice 3`, `NeuCodec`, `Mimi`, `Qwen3-Omni-30B-A3B`, `Streaming Sortformer v2/v2.1`, `pyannote 3.1 / community-1`, `Kyutai Pocket TTS` (HF-gated commercial `CC-BY-4.0`, `L13`), `Silero VAD v5`, `Smart-Turn v3`, `AudioSeal`/`WavMark`/`SilentCipher`, `Emilia-YODAS` (isolated), `UltraVoice`.
> - **Yellow Light (Revenue / DAU / Framework / Region / Subset Gates)**: `Gemma 4` (audio on `E2B`/`E4B`/`12B Unified` only, `L02`), `LFM2/3` (`<= 10M USD` rev, `L15`), `MiniMax-Music3` (`< 20M USD` rev, `L26`), `LTX-2/2.5` (`< 10M USD ARR`, `L10`), `Fish Audio Drama 3` (FACL `< 500k USD`, no hosted service, `L10`), `Stable Codec/Audio` (`< 1M USD ARR`, `L17`), `Baichuan-Omni-1.5` (`< 1M DAU` + written approval, `L10`), `livekit/turn-detector` (LiveKit-bound, `L07`), `HunyuanVideo-Foley` (excludes EU/UK/KR, `L18`), `sam-audio` (SAM License, `L13`).
> - **Red Light (NC Taint / Strong Copyleft / Missing LICENSE)**: `Fish Audio S2-Pro` (Research License, zero free commercial quota, `L10`), original `Emilia`-tainted weights (`F5-TTS`/`Spark-TTS`/`X-Codec 2.0`/`ZipVoice`/`LLaSE-G1`, `L05`), `FlowDec` (all `CC-BY-NC-4.0`, `L06`), `DiffRhythm 2` default `MuQ-MuLan-large` NC dep (`L27`), `DiariZen` 2026 weights (`CC-BY-NC-4.0`, `L28`), `Voxtral-4B-TTS` (`L03`), `Qwen2.5-Omni-3B` (`L01`), `WenetSpeech`/`Expresso`/`EARS`/`AudioSkills-XL` (`L24`), `Seed-VC` (`GPL-3.0`, `L23`), `Unsloth Studio UI` (`AGPL-3.0`, `L09`), `LivePortrait` default `InsightFace` (`L11`), `asvspoof5`/`dynamic-superb` (no root LICENSE, `L14`).

---

## 1. Corpus & Benchmark Evaluation Methodology (`[B-Official Docs & Paper]`)

> **Interactive Full Registry (Single Source)**: All **88 verified corpora** (ASR/ST, TTS/emotion, full-duplex dialogue, music/SFX/AV, clinical/scientific) and **88 verified benchmarks** (`1,211` fields) live in [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and render live with track, license, sample-rate, and metric filters in the **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html)**.

### 1.1 Eight Reporting Elements & Four Audio Evaluation Red Lines

Every quantitative audio claim must specify eight elements—**dataset and split, acoustic condition, causal/lookahead setup, metric definition and direction, matched baseline, aggregation and seeds, hardware/latency context, and primary source**—while enforcing four red lines (automated in `workshops/02_codec_eval_and_redlines/` and [HB-07](07_capstone_voice_agent_and_omni_sft.md)):

1. **Never compare absolute MOS across different listening panels**: Report same-panel paired blind CMOS, MUSHRA, or confidence intervals.
2. **Proxy metrics never replace human listening**: `UTMOS`, `FAD`, and LLM judges carry systematic bias. Anchor cross-model voice cloning to raw-audio `SIM-o` (never reconstructed `SIM-r`), and pin identical text normalizers on both reference and hypothesis.
3. **Separate `streaming`, `strictly causal`, and hop-normalized `RTF`**: Normalize real-time factor strictly by **new hop duration** ($\mathrm{RTF}_{\mathrm{hop}} = T_{\mathrm{comp}}/D_{\mathrm{hop}} < 1$), stating lookahead $N_{\mathrm{look}}$, GPU SKU, and concurrent streams.
4. **Always run artifact probes**: After quantization, enhancement, or low-bitrate coding, audit Mandarin four-tone $f_0$, 4–8 kHz fricative retention, and emotion SER alongside clean WER.

### 1.2 Seven Saturated or Legacy Baselines (`[Historical / Sanity Baseline Only]`)

These seven classics are saturated or structurally flawed in 2026; keep them for sanity checks only:

| No. | Saturated / Legacy Baseline | Why Saturated or Outdated | Modern Replacement |
| :-: | :--- | :--- | :--- |
| **1** | **LibriSpeech `test-clean` (ASR)** | Clean read WER saturated `<1.5%`; keep for codec/punctuation checks only | **Open ASR 9-set (w/ `URGENT24`)**, **CHiME-7/8**, **FLEURS**, **GigaSpeech 2** |
| **2** | **LJSpeech** | Single speaker, 24 h; useful only for toy vocoder/flow debugging | **LibriTTS-R**, **Emilia-YODAS** (CC-BY-4.0), **CV3-Eval** |
| **3** | **ESC-50** | Only 2,000 clips (supervised `>97%`, zero-shot CLAP `>90%`) | **FSD50K**, **MMAU-Pro**, **MMAR**, **AudioSet** |
| **4** | **VoiceBank+DEMAND** | Only 2 test speakers (824 clips); severe overfitting risk | **URGENT 2024–2026** (`2601.13531`), **DNS Challenge** |
| **5** | **ASVspoof 2019 (LA)** | Studio VCTK silence bias; high scorers fail in the wild | **ASVspoof 5** (`2601.03944`, 32 attacks), **SpoofCeleb**, **CodecFake+**, **MLAAD** |
| **6** | **Million Song Dataset (MSD)** | Copyrighted—no raw waveforms, legacy features only | **MTG-Jamendo**, **FMA**, **SongDescriber**, **MuChoMusic**, **Slakh2100** |
| **7** | **SUPERB v1** (& clean `SEED-TTS-Eval`) | Frozen SSL probes and clean EN/ZH TTS WER (below human `2.14%/1.26%`) saturated | **Dynamic-SUPERB P2**, **MMAU-Pro**, **CV3-Eval**, **EmergentTTS-Eval**, **TTSDS2** |

---

## 2. Closed Systems, SOTA Matrices & Three-Track Cost Anti-Drift Rules (`[B-Official Docs & Paper]`)

> **Single Source & Live Cost Calculator**: All 10 closed-source families / 17 system cards, 2026–2027 Q1 deprecation and price-hike timelines, 7 SOTA matrices (Matrices 1–7), and commercial vs. self-hosted cost tables render automatically from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) inside **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html)** (Tabs 1–4). Interactive dual-H100 HA break-even checks also run in [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

Enforce five anti-drift guardrails whenever reading leaderboards, closed APIs, or cost snapshots:

1. **Never merge split revisions or checkpoint sizes**: Keep Open ASR 8-set, 7-set, and 2026 9-set separate; `MMAU` original `test-mini` vs. `v05.15.25` differs by 5–6 pp; split `Video-MME` by `w/ audio`, `w/o sub`, and `w/ sub`; separate `CosyVoice 3` 0.5B vs. 1.5B.
2. **Track simulator versions and deprecated APIs**: Separate $\tau^3$-Voice `user_sim_v1.1` from `v1.0`. Never carry deprecated `grok-voice-think-fast-1.0` scores onto `Grok Voice 3.0`, and archive `gemini-live-1 / duplex-1` and `gpt-live-1.2` distinctly from earlier previews.
3. **Verify negative evidence**: As of `2026-12-25`, open **Meta Llama 4** weights include no native audio encoder (and there is no Llama 5 audio); **Apple AFM (`2507.13575`)** is text+vision only (speech lives in `SpeLangy`/`SALAD`); **Gemma 4** supports native audio on `E2B`/`E4B`/`12B Unified` only.
4. **Check deprecation timelines before sign-off**: Inspect Tab 4 of the [Ecosystem Dashboard](../../../../site_en/ecosystem.html) for sunset dates (OpenAI 2027 Q1 retirements, Google `lyria-realtime-exp` shutdown, `gemini-3.8-flash-tts` 2027-01-01 repricing, and Hume AI EVI permanent sunset).
5. **Compare three tracks on one workload**: Normalize around a 5-minute 10-turn call, account for prefix-cache hit rates (avoiding `3.5×–5.9×` $O(K^2)$ miss bills), and include dual-H100 HA fixed costs (`dual_h100_ha_floor` break-even **`347k–1,119k min/mo`**; unredundant `h_ha_0` floor **`278k–1,071k min/mo`**).

### 2.1 Seven Quantitative SOTA Matrices (Mapped to `2026-12.json` & `ecosystem.html`)

| SOTA Matrix | Location in `2026-12.json` / Dashboard | Core Metrics & Direction | Mandatory Apples-to-Apples Checks |
| :--- | :--- | :--- | :--- |
| **Matrix 1 · Open ASR Frontier** | Tab 2 · ASR Matrix (8-set vs. 2026 9-set) | WER / CER $\downarrow$, `RTFx` $\uparrow$ | Separate 8-set, 7-set, and 9-set w/ `URGENT24`; pin text normalizer and batch size |
| **Matrix 2 · Zero-Shot TTS** | Tab 2 · `Seed-TTS-Eval` / `CV3-Eval` | WER / CER $\downarrow$, `SIM-o` $\uparrow$, TTFA $\downarrow$ | Always lock raw-reference `SIM-o`; separate CosyVoice 3 0.5B vs. 1.5B |
| **Matrix 3 · Neural Codecs** | Tab 2 · `LibriSpeech test-clean` | PESQ-WB / STOI / UTMOS / SIM $\uparrow$, dWER $\downarrow$ | Match frame rate, bitrate, and causal delay (e.g., 80 ms); isolate CMU-Arctic rows |
| **Matrix 4 · Audio Understanding** | Tab 2 · `MMAU` / `MMAR` / `MMAU-Pro` | Accuracy $\uparrow$, long-audio recall $\uparrow$ | Label `MMAU v05.15.25` and include text-only ablations against shortcuts |
| **Matrix 5 · Full-Duplex & Agents** | Tab 2 · `Full-Duplex-Bench v3` / $\tau^3$-Voice | TOR / BC / Pass@1 / arg-fill $\uparrow$ | Separate `user_sim_v1.1` vs. `v1.0`; report tool selection and argument fill separately |
| **Matrix 6 · Omni Audio-Visual** | Tab 2 · `WorldSense` / `Daily-Omni` / `Video-MME` | Cross-modal accuracy $\uparrow$ | Split `Video-MME` (`w/ audio`, `w/o sub`, `w/ sub`) and verify audio necessity |
| **Matrix 7 · Music, V2A & SE** | Tab 2 · `VGGSound` / `MusicCaps` / `URGENT` | $\mathrm{FAD}_\infty$ $\downarrow$, CLAP / SI-SDRi $\uparrow$, DeSync $\downarrow$ | Pair proxies with blind listening and AV offset checks; report unbiased $\mathrm{FAD}_\infty$ |

### 2.2 Commercial API vs. Self-Hosted Three-Track Decision Guide (`2026-12`)

| Track | Reference Stack | Best Monthly Volume & Fit | Cost & Ops Watchlist |
| :--- | :--- | :--- | :--- |
| **Track A · Budget WebRTC Cascade** | Streaming STT + light LLM + fast TTS (or EU `Voxtral 3.1`) | `< 300k min/mo`; strict tool auditability | TTS drives 40%–65% of cost; factor barge-in waste and enforce generation fencing |
| **Track B · Native Full-Duplex API** | `gemini-live-1 / duplex-1`, `gpt-live-1.2`, `Meta Muse`, `Nova 2.5 Sonic` | Sub-400 ms barge-in, live video/screen share, fast launch | Audit prefix caching and per-second billing; guard against $O(K^2)$ misses and 2027 Q1 sunsets |
| **Track C · Self-Hosted `vLLM-Omni` FP8** | Thinker-FP8 + KV-FP8 + FP16 vocoder (dual-H100 HA) | Sustained `347k–1,119k+ min/mo` or strict data residency | Lock vocoder tail at FP16, keep $\mathrm{RTF}_{\mathrm{hop}} < 0.70$, and run paralinguistic blind checks |

---

## 3. Four-Layer Open-Source License Audit & 29 Traps (`L01`–`L29`, `[A-Source Verified]` / `[B-Official Docs & Paper]`)

Checking only a GitHub root `LICENSE` badge invites compliance failures. [`SOURCES.lock.json`](../SOURCES.lock.json) and its sparse fetcher [`upstream/fetch_upstreams.py`](../upstream/fetch_upstreams.py) audit four layers across every tracked repository: **code license × weight license × upstream training data inheritance × bundled third-party dependencies**.

### 3.1 Five-Tier Fetch Policy in `SOURCES.lock.json` (268 Pinned Repositories)

[`SOURCES.lock.json`](../SOURCES.lock.json) (`schema_version: 2.1`, `verified_date: 2026-12-25`) pins **268 repositories** across Cat 1–Cat 9 (`259` GitHub + `9` Hugging Face, 100% locked to 40-char commit SHAs; browse interactively in the [Ecosystem Dashboard](../../../../site_en/ecosystem.html) and [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md)). Sparse checkout permits **201 repos** by default (`197` permissive + `4` weak copyleft) and isolates **67 repos**: **2 `strong_copyleft`** (`Plachtaa/seed-vc` GPL-3.0 and `unslothai/unsloth` AGPL-3.0 Studio/CLI, requiring `--allow-copyleft`) and **65 `non_commercial_research`** (requiring `--allow-non-commercial`), alongside `closed_api_metadata_only`.

Separate read-only code checkout from production deployment: `Amphion` and `LivePortrait` have MIT code, yet shipping their pretrained `Emilia` weights (`L05`) or default `InsightFace` detector (`L11`) still triggers non-commercial restrictions.

### 3.2 Three Major Commercial-Clean Corrections (Not Non-Commercial)

1. **`NVIDIA Streaming Sortformer v2 / v2.1` & `Canary-Qwen-2.5B`**: `v2` and `Canary-Qwen-2.5B` use **`CC-BY-4.0`**, and `v2.1` uses the **`NVIDIA Open Model License`**—all commercially permissible (only legacy offline `Sortformer v1` and `Canary v1` were `CC-BY-NC-4.0`).
2. **`pyannote/speaker-diarization-3.1` & `community-1`**: `3.1` is **`MIT`** and `community-1` is **`CC-BY-4.0`**. Hugging Face token gating tracks acceptance and **does not make weights non-commercial**.
3. **`Emilia-YODAS` (`2501.15907`, 114k+ h)**: Licensed under **`CC-BY-4.0`**. Isolating it from original non-commercial `Emilia` shards yields a clean commercial TTS corpus.

### 3.3 Master Ledger of 29 Four-Layer License Traps (`L01`–`L29`)

| ID | Project / Repo | Code License | Hidden Weight / Data / Dependency / Region Trap | Commercial Production Action |
| :-: | :--- | :--- | :--- | :--- |
| **L01** | `QwenLM/Qwen2.5-Omni` | Apache-2.0 | **Size split**: `7B` is Apache-2.0; `3B` uses Qwen Research License (NC) | Ship `7B` or all-Apache-2.0 `Qwen3-Omni-30B-A3B` |
| **L02** | `google-deepmind/gemma` | Apache-2.0 | **Generation & modality split**: `Gemma 3n` uses custom AUP; `Gemma 4` is Apache-2.0, but only `E2B`/`E4B`/`12B Unified` support native audio | Use Gemma 4 audio-capable sizes; avoid text/vision-only tiers |
| **L03** | `Mistral Voxtral` | Apache-2.0 | **Modality split**: `Realtime` ASR is Apache-2.0; `Voxtral-4B-TTS` falls under `CC-BY-NC-4.0` via EARS/CML-TTS | Use `mistral-common` + `vLLM` for ASR; switch to `Qwen3-TTS`/`CosyVoice 3` for TTS |
| **L04** | `NVIDIA/NeMo` (clean update) | Apache-2.0 | **Version split**: `Parakeet v2/v3`, `Canary v2`, `Canary-Qwen-2.5B`, and `Sortformer v2/v2.1` are commercial; only v1 was NC | Pin clean v2/v2.1 checkpoints |
| **L05** | `F5-TTS` / `Spark-TTS` / `X-Codec 2.0` / `ZipVoice` / `LLaSE-G1` | MIT / Apache-2.0 | **Data & component NC taint**: Pretrained weights inherit original `Emilia` `CC-BY-NC-4.0`; `LLaSE-G1` embeds NC `X-Codec 2.0` | Replace with clean Apache-2.0 `NeuCodec`, `CosyVoice 3`, `Qwen3-TTS`, or `VoxCPM2` |
| **L06** | `EnCodec` / `AudioCraft` / `MMAudio` / `FlowDec` / `Seamless` | MIT / CC-BY-NC-4.0 | **Code/weight split & full NC**: MIT code with NC weights; `FlowDec` is `CC-BY-NC-4.0` end to end | Keep for academic baselines; use MIT `AudioSeal`/`WavMark`/`SilentCipher` for watermarks |
| **L07** | `livekit/turn-detector` | Apache-2.0 | **Framework lock**: LiveKit Model License forbids use outside LiveKit Agents | Use pure BSD-2-Clause `pipecat-ai/smart-turn` v3 in Pipecat or custom stacks |
| **L08** | `TEN-framework` / `TEN-VAD` | Apache-2.0 + terms | **Non-OSI rider**: Restricts terminal hardware deployment and competition with Agora | Require legal sign-off, or pick pure MIT `silero-vad` |
| **L09** | `unslothai/unsloth` | Apache-2.0 / AGPL-3.0 | **Core/UI split**: Core library is Apache-2.0; Studio UI/CLI is AGPL-3.0 | Depend strictly on core Python package; exclude Studio UI from proprietary SaaS |
| **L10** | `LTX-2/2.5` / `Fish Speech` / `IndexTTS` / `Baichuan-Omni-1.5` | Apache-2.0 / Custom | **Revenue/DAU caps**: `Fish S2-Pro` is Research (zero free commercial); `Drama 3` FACL `< 500k USD` & no hosting; `LTX-2/2.5` `< 10M USD ARR`; `Baichuan-Omni-1.5` `< 1M DAU` + written request | Never ship `S2-Pro` commercially; audit ARR/DAU and hosting bans before launch |
| **L11** | `LivePortrait` / `Ditto` | MIT / Apache-2.0 | **Bundled NC detector**: Default `InsightFace` detector weights are non-commercial | Swap to clean Apache-2.0 MediaPipe before production |
| **L12** | `Audio Flamingo` / `Freeze-Omni` / `LLaMA-Omni` / `SongGeneration` / `NemotronLabs VoiceChat` | MIT / Apache-2.0 / Custom | **Research weights & OpenMDW**: First four are NC; `NemotronLabs VoiceChat 11B` uses `OpenMDW v1.1` (distinct from NVIDIA Open Model License) | Keep NC models as baselines; review NVIDIA Open Model and OpenMDW v1.1 clauses |
| **L13** | `pyannote` / `sam-audio` / `pocket-tts` (gated audit) | MIT / SAM License | **Gated commercial vs. custom AUP**: `pyannote 3.1` (MIT), `community-1` (CC-BY-4.0), and `Kyutai Pocket TTS` (MIT code, gated `CC-BY-4.0` weights) allow commercial use; `sam-audio` uses SAM License | Manage `HF_TOKEN` with attribution for `pyannote` and `Pocket TTS`; obtain legal sign-off for `sam-audio` |
| **L14** | `asvspoof5` / `dynamic-superb` | No root LICENSE | Missing root license defaults to all rights reserved; mixed upstream corpora | Internal academic evaluation only; exclude from commercial bundles |
| **L15** | `Liquid AI LFM2 / 2.5 / 3-Audio` | Custom | `LFM Open License v1.0` caps free commercial use at `<= 10M USD` annual revenue | Sign commercial license above `10M USD` revenue |
| **L16** | `Boson AI Higgs Audio v2 / v3` | Custom / Llama 3 | Weights carry Non-Commercial / Community terms plus Meta Llama 3 terms | Obtain commercial license from Boson AI before deployment |
| **L17** | `Stability AI Stable Codec / Audio` | MIT / Community | MIT code with Stability Community License weights (`< 1M USD ARR` free ceiling) | Register below `1M USD ARR`; buy commercial license above cap |
| **L18** | `Tencent HunyuanVideo-Foley` | Hunyuan Community | **Territory ban**: Explicitly excludes EU, UK, and South Korea, plus 100M MAU cap | Do not ship weights to EU, UK, or KR end users |
| **L19** | `ThinkSound` / `TangoFlux` / `AudioX` | Apache-2.0 / Research | **Compound taint**: Embeds Stable Audio VAE and trains on WavCaps (containing NC BBC SFX) | Academic baseline only; retrain with clean VAE and corpora for production |
| **L20** | `SongBloom` | Relicensed mid-stream | Changed from Apache-2.0 to `MIT-NC` after initial release | Pin commit SHA and re-audit current upstream `LICENSE` |
| **L21** | `nyrahealth/CrisperWhisper` (v1 / v2.0) | MIT / Custom | MIT inference code; standard weights fall under Nyra Health Non-Commercial | Academic use only; purchase Nyra Health Pro license for production |
| **L22** | `Supertonic-3` / `KittenTTS v2` / `NeuTTS` / `Pocket-TTS` | MIT / Apache-2.0 | **Edge TTS split**: `Supertonic` Open RAIL-M; `KittenTTS v2` Stellon Community; only `NeuTTS Air` is Apache-2.0; `Pocket-TTS` is gated `CC-BY-4.0` | Audit each model card; choose `NeuTTS Air`, `Kokoro-82M`, or gated `Pocket-TTS` |
| **L23** | `Plachtaa/seed-vc` | `GPL-3.0` | **Strong copyleft**: Linking or distributing triggers whole-package GPL-3.0 disclosure | Exclude from closed-source apps; isolated under `strong_copyleft` |
| **L24** | `XTTS-v2` / `VoiceCraft` / `AudioSkills-XL` / shard taint | CPML / OneWay NC | `XTTS-v2`/`VoiceCraft` are CPML NC; `AudioSkills-XL` is OneWay NC; unfiltered `Emilia`/`People's Speech` SA/noisy `LibriMix` (WHAM! NC) taint mixes | Compile license manifests in data pipelines to block CPML/NC/SA shards |
| **L25** | `HeAR` / `BirdNET 3.0+` / `NatureLM-audio` / `Audio2Face-3D` | Clinical / Custom | `HeAR` gated HAI-DEF; `BirdNET 3.0+` Apache-2.0+AUP (2.4 was NC-SA); `NatureLM-audio` NC-SA+Llama-3.1; `Audio2Face-3D` emotion clauses | Follow medical regulatory review; upgrade to BirdNET 3.0+; honor emotion/provenance clauses |
| **L26** | `MiniMax-Music3` | MiniMax Community | Open weights allow free commercial use only below `20M USD` annual revenue | Sign commercial agreement at or above `20M USD` revenue |
| **L27** | `DiffRhythm 2` | Apache-2.0 + NC dep | Apache-2.0 backbone, but default style branch depends on NC `MuQ-MuLan-large` | Replace or strip `MuQ-MuLan-large` before commercial release |
| **L28** | `DiariZen` (2026 weights) | MIT / Apache-2.0 / NC | Permissive code, but 2026 pretrained weights are `CC-BY-NC-4.0` | Use `Streaming Sortformer v2/v2.1` or `pyannote 3.1 / community-1` commercially |
| **L29** | `US / EU Audio AI Provenance & Biometrics` | Statutory law | CA **SB 1000** (`2026-09-30`) drops SB 942's 1M MAU floor; IL **BIPA SB 2979** caps per-person damages; **EU AI Act Art. 50** (`2026-07-20`) + **C2PA 2.5** + **FCC TCPA** 10-day opt-out | Ship machine-readable watermarks / C2PA provenance, consent logs, and 10-business-day opt-out |

---

## 4. Citation Verification & Maintainer Governance Pointer

All 831 verified arXiv entries live in [`reports/reference_titles.json`](../../../../reports/reference_titles.json). Always confirm primary PDF versions and table numbers rather than copying arXiv IDs from secondary summaries.

> **Maintainer Governance Ledger**: The **21 permanently banned arXiv IDs, 6 retired acronyms, high-confusion paper corrections, technical specification disambiguations, and 18 upstream repo migrations** live exclusively in **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md)**, guarded automatically by `scripts/audit_fact_preservation.py` and `scripts/style_lint.py`.

---

## Further Navigation

- Interactive leaderboards, 88 datasets / 88 benchmarks explorer, and three-track cost calculator: **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html)** (rendered from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and [`SOURCES.lock.json`](../SOURCES.lock.json)).
- Evaluation math, Four Red Lines, and selection trees: [Chapter 15](../../../../chapters_en/15_evaluation-benchmarks-selection.md) ([`fig128`](../../../../figures_en/fig128_concept_four_eval_redlines.png), [`fig129`](../../../../figures_en/fig129_concept_selection_decision_tree.png), [`fig160`](../../../../figures_en/fig160_ch14_bt_elo_ci_fad_inf.png)) and [Chapter 16](../../../../chapters_en/16_safety-watermarking-privacy.md).
- Companion benchmark authority and governance docs: [`docs/benchmark-sources.md`](../../../../docs/benchmark-sources.md), [`docs/source-authority.md`](../../../../docs/source-authority.md#english), [`docs/evidence-review.md`](../../../../docs/evidence-review.md), and [`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md).
