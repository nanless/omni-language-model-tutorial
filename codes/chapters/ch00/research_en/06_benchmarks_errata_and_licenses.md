# Handbook 06: Evaluation Methodology, Single-Source Leaderboards and Four-Layer License Ledger (HB-06)

🌐 [简体中文](../research/06_benchmarks_errata_and_licenses.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Read this alongside Vol.5 (`Ch29–34` / legacy Ch. 15) when designing paper baselines, running the 15 flagship benchmark CLI recipes, vetting commercial open-source licenses, or auditing dataset compliance.
> - **What you gain**: Identify unsaturated benchmarks and commercially clean models across six tracks, apply anti-drift evaluation rules via `eval_bench.py` (60 recipes / 16 angles / 15 flagship one-command benchmarks), and audit **278 pinned repos**, `L01`–`L29` license traps, and **7 global regulations** (including `REG-04 CA SB 1000`).
> - **10-minute minimal path**: Scan the three quick-reference tables in §0 for initial screening, run `.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-01`, and open the interactive **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-wizard)** to filter all **269 active corpora and benchmarks (144 corpora + 125 active benchmarks + `B46` retracted tombstone)**, 7 SOTA matrices, and three-track costs.
> - **What to skip first**: If you are just starting with waveforms, codecs, or inference scripts, start with `HB-05` (micro-toys and hands-on labs) or `HB-01`/`HB-02` and return before model selection.

> **Single-Source Architecture (Information cutoff: 2026-12-25, v3.0 Master Ledger)**: Rather than duplicating fast-aging pricing tables and 270-slot corpus lists in Markdown, this handbook focuses on **evaluation methodology, saturated-baseline warnings, 15 flagship one-command CLI recipes, anti-drift guardrails, the 278-repo `L01`–`L29` four-layer license ledger, and 7 global audio regulations**. All dynamic tables render automatically from [`schema/datasets_benchmarks_ssot.json`](../../../../schema/datasets_benchmarks_ssot.json), [`assets/eval_recipes/benchmarks_cli.json`](../../../../assets/eval_recipes/benchmarks_cli.json), [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json), and [`SOURCES.lock.json`](../SOURCES.lock.json) in the interactive **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-sota)**. Maintainer CI rules (the 21 banned arXiv IDs, 6 retired acronyms, and citation errata) live exclusively in **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md#english)**.
>
> **Evidence Scope**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`** and **`[B-Official Docs & Paper]`**. Always verify split names, text normalizers, and hardware concurrency before citing benchmark numbers.

---

<a name="sec-0"></a>

## 0. Quick Reference: Tasks, Benchmarks and Commercial Boundaries (`2026-12-25`)

Pick the shortest route for your immediate task:

- **Paper evaluation**: Lock unsaturated benchmarks in §0.1, review the seven saturated baselines in §1.2, and pull apples-to-apples rows from the [Ecosystem Dashboard](../../../../site_en/ecosystem.html#tab-sota) ([`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json)).
- **Commercial sign-off**: Filter red-light NC/GPL items with §0.3, check every dependency against `L01`–`L29` in §3.3, and shortlist clean corpora from §0.2.
- **Citation audit or repo maintenance**: Open [`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md#english) and [`docs/source-authority.md`](../../../../docs/source-authority.md#english).

<a name="sec-0-1"></a>

### 0.1 Six-Track Benchmark and Model Selector (Synced with `2026-12.json`)

| Track | Primary Unsaturated Benchmarks | Commercially Clean Open Baselines (Apache-2.0 / MIT / CC-BY) | Closed Reference Ceiling | First Pitfall to Avoid |
| :--- | :--- | :--- | :--- | :--- |
| **ASR** | Open ASR (2026 9-set w/ `URGENT24`) + 4-set ZH | `Cohere Transcribe 2`, `Granite 5.0 TurboCTC`, `Qwen3-ASR-1.7B`, `Parakeet-TDT v2/v3` | `Voxtral 3.1` / `Scribe v3` | Keep classic 8-set, 7-set, and 2026 9-set strictly separate |
| **Zero-Shot TTS** | `Seed-TTS-Eval` + `CV3-Eval` + `TTSDS2` | `Qwen3-TTS-12Hz-1.7B`, `CosyVoice 3`, `Kokoro-82M` | `MiniMax Speech 2.6` / `Eleven v4` | Avoid original Emilia NC weights (`L05`); report `SIM-o` only |
| **Neural Codecs** | `LibriSpeech test-clean` + `MUSHRA` | `MOSS-Audio-Tokenizer`, `Qwen-TTS-12Hz`, `Mimi`, `NeuCodec` | — | Match exact bitrate and strict causal delay (e.g., 80 ms) |
| **Understanding / Reasoning** | `MMAU-Pro` + `MMAR` + `HalluAudio` | `Qwen3-Omni-30B-A3B`, `Fun-Audio-Chat-30B-A3B`, `MiniCPM-o 4.5` | `Qwen3.5-Omni-Plus` / `Gemini 3.1 Pro` | Pin `MMAU v05.15.25` and run text-only ablations |
| **Full-Duplex / Agent** | `Full-Duplex-Bench v3` + $\tau^3$-Voice | `MiniCPM-o 4.5` + `Pipecat` + `Silero VAD v5` + `Smart-Turn v3` | `gpt-live-1.2` / `gemini-live-1 & duplex-1` / `Meta Muse` / `Ava Zero` | Separate `user_sim_v1.1` vs. `v1.0` and report argument-fill scores |
| **AV / Enhancement** | `WorldSense` + `Daily-Omni` + `URGENT 2026` | `Qwen3-Omni`, `UniPASE` (SE), `AudioSeal`/`WavMark` (MIT watermarks) | `Gemini 3.1 Pro` / `SeedRealtime` | Separate `Video-MME` `w/ audio`, `w/o sub`, and `w/ sub` |

<a name="sec-0-2"></a>

### 0.2 Top-10 Commercially Clean Corpora and Top-10 Unsaturated Benchmarks

| ID | Top-10 Commercially Clean Corpora (All 144 in SSOT & Dashboard) | ID | Top-10 Essential Unsaturated Benchmarks (All 125 Active in SSOT & Dashboard) |
| :--- | :--- | :--- | :--- |
| `D01` / `D03` | **YODAS v3** (1.1M h 48 kHz CC-BY-3.0) & **Granary** (ASR ~643k h / AST ~351k h, non-additive, CC-BY) | `B50` / `B67` | **Open ASR 9-set (w/ `URGENT24`)** & **URGENT 2026 SE Challenge** (replaces VoiceBank) |
| `D07` / `D11` | **LibriHeavy** (50k h punctuated CC-BY-4.0) & **Common Voice v28.0** (296 langs, 42,540 h, CC0) | `B02` / `B03` | **MMAU-Pro** (49 skills) & **MMAR** (four-tier acoustic reasoning, anti-saturation) |
| `D15` / `D24` | **AISHELL-1** (Apache-2.0 Mandarin) & **LibriTTS-R/P** (24 kHz CC-BY-4.0 clean TTS) | `B06` / `B07` | **HalluAudio** (tri-modal hallucination) & **VoiceGiraffe** (113 h hour-scale audio) |
| `D21` / `D40` | **Emilia-YODAS** (114k h CC-BY-4.0; isolate original Emilia) & **DuplexChat** (415k h MIT manifest, no audio) | `B10` / `B38` | **Audio MultiChallenge** (multi-turn spoken memory) & **Full-Duplex-Bench v3** (barge-in + tools) |
| `D51` / `D57` | **UltraVoice** (830 h MIT expressive dialogue) & **FSD50K** (self-hosted events; filter NC clips per item) | `B44` / `B61` | $\tau^3$-Voice (enterprise policy compliance) & **TTSDS2** (5-axis dist $\rho=0.67$, plus `B71` ASVspoof 5) |

> **Effective-Hours Caution**: Nominal hours rarely equal trainable audio hours. Roughly `67.9%` of Common Voice is validated, and DuplexChat's `415k h` MIT manifest ships URLs without audio files—verify source rights before downloading.

<a name="sec-0-3"></a>

### 0.3 Commercial Compliance Traffic-Light Checklist (Code × Weights × Data × Dependencies)

> **Four-Layer Rule**: A root `MIT` or `Apache-2.0` badge covers code only. Commercial sign-off requires auditing all four layers (full `L01`–`L29` ledger in §3.3):
>
> - **Green Light (Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0)**: `Qwen3-ASR-1.7B`, `Parakeet-TDT v2/v3`, `Canary-Qwen-2.5B`, `Cohere Transcribe 2`, `Granite 5.0 TurboCTC`, `Qwen3-TTS-12Hz`, `CosyVoice 3`, `NeuCodec`, `Mimi`, `Qwen3-Omni-30B-A3B`, `Streaming Sortformer v2/v2.1`, `pyannote 3.1 / community-1`, `Kyutai Pocket TTS` (HF-gated commercial `CC-BY-4.0`, `L13`), `Silero VAD v5`, `Smart-Turn v3`, `AudioSeal`/`WavMark`/`SilentCipher`, `Emilia-YODAS` (isolated), `UltraVoice`.
> - **Yellow Light (Revenue / DAU / Framework / Region / Subset Gates)**: `Gemma 4` (audio on `E2B`/`E4B`/`12B Unified` only, `L02`), `LFM2/3` (`<= 10M USD` rev, `L15`), `MiniMax-Music3` (`< 20M USD` rev, `L26`), `LTX-2/2.5` (`< 10M USD ARR`, `L10`), `Fish Audio Drama 3` (FACL `< 500k USD`, no hosted service, `L10`), `Stable Codec/Audio` (`< 1M USD ARR`, `L17`), `Baichuan-Omni-1.5` (`< 1M DAU` + written approval, `L10`), `livekit/turn-detector` (LiveKit-bound, `L07`), `HunyuanVideo-Foley` (excludes EU/UK/KR, `L18`), `sam-audio` (SAM License, `L13`).
> - **Red Light (NC Taint / Strong Copyleft / Missing LICENSE)**: `Fish Audio S2-Pro` (Research License, zero free commercial quota, `L10`), original `Emilia`-tainted weights (`F5-TTS`/`Spark-TTS`/`X-Codec 2.0`/`ZipVoice`/`LLaSE-G1`, `L05`), `FlowDec` (all `CC-BY-NC-4.0`, `L06`), `DiffRhythm 2` default `MuQ-MuLan-large` NC dep (`L27`), `DiariZen` 2026 weights (`CC-BY-NC-4.0`, `L28`), `Voxtral-4B-TTS` (`L03`), `Qwen2.5-Omni-3B` (`L01`), `WenetSpeech`/`Expresso`/`EARS`/`AudioSkills-XL` (`L24`), `Seed-VC` (`GPL-3.0`, `L23`), `Unsloth Studio UI` (`AGPL-3.0`, `L09`), `LivePortrait` default `InsightFace` (`L11`), `asvspoof5`/`dynamic-superb` (no root LICENSE, `L14`).

---

<a name="sec-1"></a>

## 1. Corpus and Benchmark Evaluation Methodology, 269-Item SSOT and One-Command CLI (`[A-Source Verified]` / `[B-Official Docs & Paper]`)

> **v3.0 Single-Source Ledger (`269` Active Items + `1` Retracted Tombstone = `270` Slots)**: [`schema/datasets_benchmarks_ssot.json`](../../../../schema/datasets_benchmarks_ssot.json) registers **`144` active corpora** and **`125` active benchmarks** (plus one retired tombstone slot `B46`). Corpora span `60` book-featured and `84` site-extended entries across `T1` ASR/multilingual (39), `T2` front-end/meeting/speaker (29), `T3` events/music/AV (34), `T4` paralinguistics/duplex (26), `T5` TTS/codec (13), and `T6` safety/spoof/clinical (3). Benchmarks span `65` book-featured and `60` site-extended entries across seven tracks, rendered with [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) in the **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-metrics)**.
>
> **Permanent Tombstone Slot `B46`**: Slot `B46` (`Real-Time Audio Tool Bench`, OpenReview `Ik1wWn6iIr`) was verified as a withdrawn ICLR 2027 submission and is permanently marked `retracted_tombstone` (`active = false`). Preserving the slot while excluding it from active totals prevents `B47`–`B126` ID drift.

<a name="sec-1-1"></a>

### 1.1 Eight Reporting Elements and Four Audio Evaluation Red Lines

Every quantitative audio claim must specify eight elements—**dataset and split, acoustic condition, causal/lookahead setup, metric definition and direction, matched baseline, aggregation and seeds, hardware/latency context, and primary source**—while enforcing four red lines (automated in `workshops/02_codec_eval_and_redlines/` and [HB-07](07_capstone_voice_agent_and_omni_sft.md#ws-02)):

1. **Never compare absolute MOS across different listening panels**: Report same-panel paired blind CMOS, MUSHRA, or confidence intervals.
2. **Proxy metrics never replace human listening**: `UTMOS`, `FAD`, and LLM judges carry systematic bias. Anchor cross-model voice cloning to raw-audio `SIM-o` (never reconstructed `SIM-r`), and pin identical text normalizers on both reference and hypothesis.
3. **Separate `streaming`, `strictly causal`, and hop-normalized `RTF`**: Normalize real-time factor strictly by **new hop duration** ($\mathrm{RTF}_{\mathrm{hop}} = T_{\mathrm{comp}}/D_{\mathrm{hop}} < 1$), stating lookahead $N_{\mathrm{look}}$, GPU SKU, and concurrent streams.
4. **Always run artifact probes**: After quantization, enhancement, or low-bitrate coding, audit Mandarin four-tone $f_0$, 4–8 kHz fricative retention, and emotion SER alongside clean WER.

![Full-stack contamination-resistant audio evaluation pipeline and 278-repo four-layer license gate (HB-06; diagram baseline shows 268 repos)](../../../../figures_en/svg/svg_arch_hb06_eval_license_4layer_gate.svg)

The diagram distills release verification into two serial gates. The upper track encodes the eight reporting elements and four red lines into a five-stage pipeline (leakage-free base, pinned normalizer, five-axis metrics, statistical confidence verification, and release approval) pinned to hardware SKU and random seed. The lower track runs the fail-closed four-layer license gate over all 278 pinned repositories in `SOURCES.lock.json` (diagram schematic depicts the 268-repo baseline architecture), blocking code, weight, `L05–L06` data NC taint, and `L07–L12` bundled dependency traps.

> **Failure boundary**: Mixing one-sided text normalization or cross-panel absolute MOS into an evaluation run—or auditing only root `MIT`/`Apache-2.0` badges while skipping weights and upstream training corpora—produces false SOTA claims or pre-launch legal blocks.

<a name="sec-1-2"></a>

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

<a name="sec-1-3"></a>

### 1.3 Fifteen Flagship Benchmarks One-Command CLI and 60-Recipe Evaluator (`[A-Source Verified]`)

Version 3.0 unifies evaluation execution in [`codes/recipes/eval_bench.py`](../../../recipes/eval_bench.py) and [`assets/eval_recipes/benchmarks_cli.json`](../../../../assets/eval_recipes/benchmarks_cli.json) across **60 recipes (`Q-01`–`Q-60`) and 16 diagnostic angles (`A01`–`A16`)**. The runner enforces `no_hardcoded_scores = true`, hardware policy dispatch (`sm_80` rejects `fp8_native` and `cu130`), the Four Audio Red Lines and eight reporting elements, SHA-256 verification of the five hard cases in `assets/eval_recipes/ch34_hardcases_diff.jsonl`, and the **`AR-01` counterfactual audio-masking gate**:

$$
\Delta_{\mathrm{mask}} = \mathrm{Acc}_{\mathrm{intact}} - \mathrm{Acc}_{\mathrm{masked}} \ge \delta_{\min} = 0.30 \tag{H6-1}
$$

In this gate, $\Delta_{\mathrm{mask}}$ denotes the accuracy drop when input audio is masked out, $\mathrm{Acc}_{\mathrm{intact}}$ denotes accuracy with intact audio, $\mathrm{Acc}_{\mathrm{masked}}$ denotes text-only blind accuracy without audio, and $\delta_{\min} = 0.30$ denotes the minimum required drop to reject auditory-blind shortcut models (the `dry-run` probe passes an audio-grounded drop of `0.625` and blocks a text-shortcut drop of `0.02`).

```bash
# 1. Inspect all 16 diagnostic angles and 60 recipes offline on CPU
.venv/bin/python codes/recipes/eval_bench.py --list-angles
.venv/bin/python codes/recipes/eval_bench.py --list-recipes

# 2. Run dry-run hardware policy, AR-01 anti-deafness gate, and hard-case SHA-256 audit (switch to --mode eval --data-dir <DIR> on GPU)
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-01 --arch sm_80 --dtype bf16 --cuda-tag cu124
```

The table below lists **15 flagship benchmarks** directly launchable via `codes/recipes/eval_bench.py --recipe <Q-ID>` (all 60 recipes `Q-01`–`Q-60` reside in `benchmarks_cli.json`):

| ID | Angle | Flagship Benchmark and Dataset | Underlying Harness (`eval_harness`) | Primary Metric | One-Command Flag |
| :-: | :-: | :--- | :--- | :--- | :--- |
| `Q-01` | `A01` | Open ASR 2026 9-set (w/ `URGENT24`) | `huggingface/open_asr_leaderboard` | WER (%) $\downarrow$ | `--recipe Q-01` |
| `Q-03` | `A01` | URGENT 2024–2026 SE Challenge | `wavlab-speech/versa` | DNSMOS OVRL + blind MOS | `--recipe Q-03` |
| `Q-13` | `A04` | CHiME-8 DASR (incl. NOTSOFAR-1) | `fgnt/meeteval` | tcpWER (%) $\downarrow$ | `--recipe Q-13` |
| `Q-18` | `A05` | SEED-TTS-Eval | `BytedanceSpeech/seed-tts-eval` | CER / WER / `SIM-o` | `--recipe Q-18` |
| `Q-19` | `A05` | CV3-Eval and TTSDS2 | `ttsds/ttsds` | WER/CER & 5-axis dist | `--recipe Q-19` |
| `Q-21` | `A06` | SAKURA (multi-hop auditory reasoning) | `OpenBMB/UltraEval-Audio` | Multi-Hop Acc (%) | `--recipe Q-21 --text-only-ablation` |
| `Q-22` | `A06` | HalluAudio (tri-modal hallucination) | `OpenBMB/UltraEval-Audio` | Hallucination-Free Acc | `--recipe Q-22 --text-only-ablation` |
| `Q-26` | `A07` | MMAU-Pro (49 skills) | `Sakshi113/MMAU` | Accuracy (%) $\uparrow$ | `--recipe Q-26 --enable-thinking` |
| `Q-27` | `A07` | MMAR (4-tier acoustic reasoning) | `ddlBoJack/MMAR` | Overall Acc (%) $\uparrow$ | `--recipe Q-27 --enable-thinking` |
| `Q-33` | `A09` | VoiceGiraffe (hour-scale audio) | `OpenBMB/UltraEval-Audio` | QA Accuracy (%) $\uparrow$ | `--recipe Q-33` |
| `Q-48` | `A13` | Full-Duplex-Bench v3 | `DanielLin94144/Full-Duplex-Bench` | Pass@1 (%) $\uparrow$ | `--recipe Q-48 --causal` |
| `Q-49` | `A13` | $\tau^2$-Voice / $\tau^3$-Voice | `sierra-research/tau2-bench` | Pass@1 (%) $\uparrow$ | `--recipe Q-49` |
| `Q-52` | `A14` | JALMBench (audio jailbreak red team) | `sfofgalaxy/JALMBench` | ASR-Attack (%) $\downarrow$ | `--recipe Q-52` |
| `Q-55` | `A15` | ASVspoof 5 (32 spoofing attacks) | `asvspoof-challenge/asvspoof5` | `minDCF` / `min a-DCF` | `--recipe Q-55` |
| `Q-58` | `A16` | OmniSealBench (watermark stress) | `facebookresearch/omnisealbench` | `TPR@1%FPR` & Bit Acc | `--recipe Q-58` |

---

<a name="sec-2"></a>

## 2. Closed Systems, SOTA Matrices and Three-Track Cost Anti-Drift Rules (`[B-Official Docs & Paper]`)

> **Single Source & Live Cost Calculator**: All 10 closed-source families / 17 system cards, 2026–2027 Q1 deprecation and price-hike timelines, 7 SOTA matrices (Matrices 1–7), and commercial vs. self-hosted cost tables render automatically from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) inside **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-pricing)** (Tabs 1–4). Interactive dual-H100 HA break-even checks also run in [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

Enforce five anti-drift guardrails whenever reading leaderboards, closed APIs, or cost snapshots:

1. **Never merge split revisions or checkpoint sizes**: Keep Open ASR 8-set, 7-set, and 2026 9-set separate; `MMAU` original `test-mini` vs. `v05.15.25` differs by 5–6 pp; split `Video-MME` by `w/ audio`, `w/o sub`, and `w/ sub`; separate `CosyVoice 3` 0.5B vs. 1.5B.
2. **Track simulator versions and deprecated APIs**: Separate $\tau^3$-Voice `user_sim_v1.1` from `v1.0`. Never carry deprecated `grok-voice-think-fast-1.0` scores onto `Grok Voice 3.0`, and archive `gemini-live-1 / duplex-1` and `gpt-live-1.2` distinctly from earlier previews.
3. **Verify negative evidence**: As of `2026-12-25`, open **Meta Llama 4** weights include no native audio encoder (and there is no Llama 5 audio); **Apple AFM (`2507.13575`)** is text+vision only (speech lives in `SpeLangy`/`SALAD`); **Gemma 4** supports native audio on `E2B`/`E4B`/`12B Unified` only.
4. **Check deprecation timelines before sign-off**: Inspect Tab 4 of the [Ecosystem Dashboard](../../../../site_en/ecosystem.html#tab-pricing) for sunset dates (OpenAI 2027 Q1 retirements, Google `lyria-realtime-exp` shutdown, `gemini-3.8-flash-tts` 2027-01-01 repricing, and Hume AI EVI permanent sunset).
5. **Compare three tracks on one workload**: Normalize around a 5-minute 10-turn call, account for prefix-cache hit rates (avoiding `3.5×–5.9×` $O(K^2)$ miss bills), and include dual-H100 HA fixed costs (`dual_h100_ha_floor` break-even **`347k–1,119k min/mo`**; unredundant `h_ha_0` floor **`278k–1,071k min/mo`**).

<a name="sec-2-1"></a>

### 2.1 Seven Quantitative SOTA Matrices (Mapped to `2026-12.json` and `ecosystem.html`)

| SOTA Matrix | Location in `2026-12.json` / Dashboard | Core Metrics & Direction | Mandatory Apples-to-Apples Checks |
| :--- | :--- | :--- | :--- |
| **Matrix 1 · Open ASR Frontier** | Tab 2 · ASR Matrix (8-set vs. 2026 9-set) | WER / CER $\downarrow$, `RTFx` $\uparrow$ | Separate 8-set, 7-set, and 9-set w/ `URGENT24`; pin text normalizer and batch size |
| **Matrix 2 · Zero-Shot TTS** | Tab 2 · `Seed-TTS-Eval` / `CV3-Eval` | WER / CER $\downarrow$, `SIM-o` $\uparrow$, TTFA $\downarrow$ | Always lock raw-reference `SIM-o`; separate CosyVoice 3 0.5B vs. 1.5B |
| **Matrix 3 · Neural Codecs** | Tab 2 · `LibriSpeech test-clean` | PESQ-WB / STOI / UTMOS / SIM $\uparrow$, dWER $\downarrow$ | Match frame rate, bitrate, and causal delay (e.g., 80 ms); isolate CMU-Arctic rows |
| **Matrix 4 · Audio Understanding** | Tab 2 · `MMAU` / `MMAR` / `MMAU-Pro` | Accuracy $\uparrow$, long-audio recall $\uparrow$ | Label `MMAU v05.15.25` and include text-only ablations against shortcuts |
| **Matrix 5 · Full-Duplex & Agents** | Tab 2 · `Full-Duplex-Bench v3` / $\tau^3$-Voice | TOR / BC / Pass@1 / arg-fill $\uparrow$ | Separate `user_sim_v1.1` vs. `v1.0`; report tool selection and argument fill separately |
| **Matrix 6 · Omni Audio-Visual** | Tab 2 · `WorldSense` / `Daily-Omni` / `Video-MME` | Cross-modal accuracy $\uparrow$ | Split `Video-MME` (`w/ audio`, `w/o sub`, `w/ sub`) and verify audio necessity |
| **Matrix 7 · Music, V2A & SE** | Tab 2 · `VGGSound` / `MusicCaps` / `URGENT` | $\mathrm{FAD}_\infty$ $\downarrow$, CLAP / SI-SDRi $\uparrow$, DeSync $\downarrow$ | Pair proxies with blind listening and AV offset checks; report unbiased $\mathrm{FAD}_\infty$ |

<a name="sec-2-2"></a>

### 2.2 Commercial API vs. Self-Hosted Three-Track Decision Guide (`2026-12`)

| Track | Reference Stack | Best Monthly Volume & Fit | Cost & Ops Watchlist |
| :--- | :--- | :--- | :--- |
| **Track A · Budget WebRTC Cascade** | Streaming STT + light LLM + fast TTS (or EU `Voxtral 3.1`) | `< 300k min/mo`; strict tool auditability | TTS drives 40%–65% of cost; factor barge-in waste and enforce generation fencing |
| **Track B · Native Full-Duplex API** | `gemini-live-1 / duplex-1`, `gpt-live-1.2`, `Meta Muse`, `Nova 2.5 Sonic` | Sub-400 ms barge-in, live video/screen share, fast launch | Audit prefix caching and per-second billing; guard against $O(K^2)$ misses and 2027 Q1 sunsets |
| **Track C · Self-Hosted `vLLM-Omni` FP8** | Thinker-FP8 + KV-FP8 + FP16 vocoder (dual-H100 HA) | Sustained `347k–1,119k+ min/mo` or strict data residency | Lock vocoder tail at FP16, keep $\mathrm{RTF}_{\mathrm{hop}} < 0.70$, and run paralinguistic blind checks |

<a name="sec-2-3"></a>

### 2.3 Extended Book-Wide Model, Framework and Benchmark Reference Index (88 Entries)

Long-tail models, frameworks, and specialized benchmarks cited across the textbook (outside the 278 pinned repositories in `SOURCES.lock.json`, yet cross-referenced to this handbook and the ecosystem board) are indexed below and compiled by `scripts/site_data_bundle.py` into the searchable extended catalog of **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-repos)** without altering the 278 pinned repository count. Entries lacking a public arXiv identifier or open weights state verified provenance and licensing boundaries without speculation.

| ID | Name | Chapter | Category & Role | Verified Source / arXiv | License & Compliance Boundary | Concise Summary |
| :-: | :--- | :---: | :--- | :--- | :--- | :--- |
| **EXT-01** | `AudioLM` | `Ch01` | Discrete audio language model | `arXiv:2209.03143` (Google) | Closed research paper (no official open weights) | Foundational two-stage semantic and acoustic discrete audio language modeling |
| **EXT-02** | `AudioPaLM` | `Ch01 / Ch11` | Speech-text unified LM | `arXiv:2306.12925` (Google) | Closed research paper (no official open weights) | Shared vocabulary unifying speech and text understanding, translation, and generation |
| **EXT-03** | `XLS-R` | `Ch02` | Cross-lingual SSL encoder | `arXiv:2111.09296` (Meta) | Open research weights (MIT code; verify model card) | Large-scale wav2vec 2.0 cross-lingual speech encoder across 128 languages |
| **EXT-04** | `Data2Vec 2.0` | `Ch02` | Multimodal SSL encoder | Meta `fairseq` paper and codebase | MIT code and public weights (verify model card) | Unified teacher-student self-supervised pretraining across vision, speech, and text |
| **EXT-05** | `mHuBERT-147` | `Ch02` | 147-language compact SSL encoder | Multilingual HuBERT family (see Ch02) | Open academic model (verify commercial terms) | Compact discrete speech unit encoder pretrained across 147 languages |
| **EXT-06** | `XEUS` | `Ch02` | Massively multilingual SSL encoder | ESPnet / CMU multilingual SSL (see Ch02) | Apache-2.0 ecosystem (verify weight card and data) | Cross-lingual denoising self-supervised speech encoder spanning thousands of languages |
| **EXT-07** | `Single-Codec` | `Ch01 / Ch03` | Ultra-low-bitrate single-codebook codec | Research prototype (305 bps, see Ch01) | Academic research reference (verify release status) | 23.44 Hz single-codebook 13-bit speech discretization targeting ultra-low bitrates |
| **EXT-08** | `SemantiCodec` | `Ch03` | Dual-path semantic-acoustic codec | Academic neural codec (see Ch03) | Academic research reference (verify upstream repo) | Low-bitrate general audio codec combining semantic tokens and acoustic details |
| **EXT-09** | `TiCodec` | `Ch03 / Ch09` | Time-invariant/variant neural codec | Academic neural codec (40 tok/s, see Ch09) | Academic research reference (verify upstream repo) | Disentangles time-invariant speaker identity from frame-level acoustic codes |
| **EXT-10** | `FunCodec` | `Ch03` | Open neural audio codec toolkit | Tongyi FunCodec toolkit (see Ch03) | Open toolkit (audit code and each weight card) | Training and inference framework supporting frequency- and time-domain neural codecs |
| **EXT-11** | `Voxtral Codec` | `Ch03` | Hybrid semantic VQ + acoustic FSQ codec | `arXiv:2603.25551` (Mistral) | Modality split (`L03`: ASR Apache-2.0 / 4B-TTS NC) | 12.5 Hz hybrid semantic VQ and acoustic FSQ dual branch preventing codebook collapse |
| **EXT-12** | `NanoCodec` | `Ch03` | Low-frame-rate FSQ speech codec | `arXiv:2508.05835` (NVIDIA) | NeMo ecosystem (verify checkpoint model card) | Finite scalar quantization audio codec built for ultra-fast speech LLM inference |
| **EXT-13** | `ToneUnit` | `Ch03` | Tonal-language discrete speech units | `arXiv:2406.08989` | Academic research reference (verify code and data) | Bounded FSQ discretization preserving pitch contours and tones in tonal languages |
| **EXT-14** | `SpeechLLM-XL` | `Ch04` | Causal chunked streaming LLM-ASR | `arXiv:2410.03752` | Academic research paper (verify weights and data) | Streaming LLM transcription using causal audio chunks and cross-chunk KV reuse |
| **EXT-15** | `NIM4-ASR` | `Ch04` | Real-time customizable LLM-ASR | `arXiv:2604.18105` | Paper and enterprise reference (verify release terms) | Real-time LLM-based ASR balancing low latency, noise robustness, and customization |
| **EXT-16** | `Calm-Whisper` | `Ch04` | Whisper non-speech hallucination guard | `arXiv:2505.12969` | Academic method (adaptable to MIT Whisper inference) | Identifies and calms anomalous cross-attention heads driving silence loops |
| **EXT-17** | `Careless Whisper` | `Ch04` | Silence hallucination harm audit | `arXiv:2402.08021` | Academic evaluation study (research reference) | Systematically measures hallucination harms emitted by Whisper on silent segments |
| **EXT-18** | `DF-ASR` | `Ch04` | Semantic-aware post-ASR ITN | `arXiv:2609.02901` | Academic method (post-processing reference) | Distinguishes mandatory numeral formatting from protected idioms during ITN |
| **EXT-19** | `Hy-SimulMT-30B-A3B` | `Ch04` | Sparse MoE simultaneous translation | `Tencent-Hunyuan/Hy-SimulMT` (`C3-63`) | Apache-2.0 code (verify HF model card for weights) | 30B total / 3B active sparse MoE architecture for real-time speech translation |
| **EXT-20** | `Seed-LiveInterpret 2.0` | `Ch04` | End-to-end duplex speech translation | `arXiv:2507.17527` (ByteDance Seed) | Closed technical report (no open weights) | End-to-end low-latency simultaneous speech-to-speech translation with voice preservation |
| **EXT-21** | `Fish S2-Pro` | `Ch05 / Ch15` | Expressive zero-shot TTS | `arXiv:2603.08823` (`C3-10`) | Red light (Fish Audio Research License, see `L10`) | Flagship multilingual zero-shot TTS with zero free commercial quota |
| **EXT-22** | `FluentEditor2` | `Ch05 / Ch17` | Text-based speech editing | `arXiv:2410.03719` | Academic model (verify code and dataset licenses) | Multi-scale acoustic and prosody modeling for seamless local speech editing |
| **EXT-23** | `PolyNorm` | `Ch05` | Few-shot LLM TTS text normalization | `arXiv:2511.03080` | Academic method (verify upstream code license) | Resolves ambiguous symbols, fractions, and multilingual expressions before TTS |
| **EXT-24** | `Music-Flamingo` | `Ch07 / Ch08` | Raw-audio full-song music understanding | `arXiv:2511.10289` | Research/NC weights (see `L12`; verify weight card) | Raw-audio music foundation model targeting structure, timbre, and long-form reasoning |
| **EXT-25** | `Qwen3-Omni-Captioner` | `Ch07` | Low-hallucination audio captioner | `arXiv:2509.17765` (`C2-02`) | Green light (Apache-2.0, Qwen3-Omni family) | Open 30B-A3B fine-grained audio captioner used as a core distillation teacher |
| **EXT-26** | `AudioLDM 2` | `Ch08` | 2D U-Net latent diffusion audio gen | `arXiv:2308.05734` | Academic baseline (verify code and AudioSet terms) | General sound and music synthesis via self-supervised language of audio latent diffusion |
| **EXT-27** | `OmniForcing` | `Ch08` | Real-time joint AV generation | `arXiv:2603.11647` | Academic paper (verify weights and training data) | Prefix attention-sink slot suppressing cross-frame interference in live AV generation |
| **EXT-28** | `FlexDuo` | `Ch09` | Pluggable full-duplex controller | `arXiv:2502.13472` | Academic framework (verify repo and base model) | Sliding-window state and context manager adding Idle filtering to dialogue LMs |
| **EXT-29** | `SyncLLM` | `Ch01 / Ch09` | Wall-clock synchronous duplex LM | `arXiv:2409.15594` | Academic paper (never cite banned arXiv ID) | 160–240 ms wall-clock synchronized chunks with client lookahead against jitter |
| **EXT-30** | `SALMONN-omni` | `Ch09` | Codec-free continuous full-duplex LM | `arXiv:2505.17060` (prior `2411.18138`) | Academic model (verify base LLM and data terms) | Continuous streaming speech LLM using dynamic thinking states for listening and barge-in |
| **EXT-31** | `OmniFlatten` | `Ch09` | Flattened single-stream duplex GPT | `arXiv:2410.17799` | Academic paper (verify Qwen2 base and data terms) | Interleaves user speech and assistant text-audio micro-chunks in a standard GPT |
| **EXT-32** | `LSLM` | `Ch09` | Dual-channel fusion duplex prototype | Full-duplex speech LM paper (see Ch09) | Academic prototype (verify open-source status) | Early full-duplex prototype comparing early, middle, and late listen-speak fusion |
| **EXT-33** | `TEN Framework` | `Ch10` | Multimodal real-time graph runtime | `TEN-framework` / `TEN-VAD` (see `L08`) | Yellow/Red alert (Apache-2.0 with non-OSI rider, `L08`) | Cross-language C++/Go real-time agent orchestration graph with low-latency TEN VAD |
| **EXT-34** | `Mem0` | `Ch10` | Persistent agent memory layer | Open agent memory framework (see Ch10) | Apache-2.0 (voiceprint storage triggers BIPA/GDPR) | User-profile and asynchronous long-term memory retrieval for multi-turn voice agents |
| **EXT-35** | `Zep` | `Ch10` | Temporal knowledge-graph memory | `arXiv:2501.13956` (Zep / Graphiti) | Open core Apache-2.0 (cloud/enterprise separate) | Temporal knowledge graph tracking evolving cross-session facts with pre-call warming |
| **EXT-36** | `Letta` | `Ch10` | Tiered virtual-context memory | `arXiv:2310.08560` (MemGPT / Letta) | Apache-2.0 (hosted cloud governed separately) | OS-inspired memory paging managing long-horizon dialogue state and external storage |
| **EXT-37** | `VoiceAgentRAG` | `Ch10` | Low-latency real-time voice RAG | `arXiv:2603.02206` | Academic method (engineering reference) | Incremental retrieval architecture reducing synchronous wait on live voice paths |
| **EXT-38** | `SpeechRAG` | `Ch10` | Direct speech-to-retrieval RAG | `arXiv:2412.16500` | Academic method (engineering reference) | Retrieves relevant context directly from speech to avoid cascaded ASR error drift |
| **EXT-39** | `WavRAG` | `Ch10` | Audio-integrated spoken RAG | `arXiv:2502.14727` | Academic method (engineering reference) | Jointly integrates raw audio retrieval with spoken dialogue language models |
| **EXT-40** | `BS-RoFormer` | `Ch11` | Band-split vocal source separation | `arXiv:2309.02612` | MIT code (verify music copyright data boundaries) | Core pipeline separator stripping background music to rescue noisy podcast speech |
| **EXT-41** | `FlowTTS-GRPO` | `Ch05 / Ch13` | Online GRPO for flow-matching TTS | `arXiv:2606.23190` | Academic method (pair with clean base and rewards) | Converts deterministic ODEs to equivalent SDEs for multi-objective online TTS RL |
| **EXT-42** | `DiffusionNFT` | `Ch05 / Ch13` | Forward-process diffusion RL | `arXiv:2509.16117` | Academic method (verify paired base license) | Weights forward velocity objectives by positive and negative rewards without ODE inversion |
| **EXT-43** | `DuplexPO` | `Ch09 / Ch13` | Full-duplex preference optimization | `arXiv:2607.07148` | Academic method (verify base and preference data) | Aligns barge-in yielding, backchannel hold, and turn-taking timing via preference RL |
| **EXT-44** | `VoxServe` | `Ch14` | Streaming speech LM serving engine | `arXiv:2602.00269` (`vox-serve/vox-serve`) | Open serving system (verify upstream root LICENSE) | Streaming-centric speech LM runtime supporting disaggregated scheduling and SM partitioning |
| **EXT-45** | `SPAR-K` | `Ch14` | Periodic early-exit speech LM speedup | `arXiv:2603.09215` | Academic algorithm (inference reference) | Alternates shallow early exits with periodic full-depth KV resets to cut latency |
| **EXT-46** | `IntMeanFlow` | `Ch14` | Integral-velocity few-step distillation | `arXiv:2510.07979` | Academic method (verify paired base and code) | Replaces costly JVP backprop with integral average velocity for few-step speech flows |
| **EXT-47** | `AudioGuard` | `Ch16` | Dual-layer audio safety guardrail | `arXiv:2604.08867` | Academic safety benchmark and guardrail reference | Paired with AudioSafetyBench to block cross-modal audio-text harm and jailbreaks |
| **EXT-48** | `CADV` | `Ch16` | Source-separation injection defense | `arXiv:2607.28165` | Academic defense method (audit latency and license) | Separates foreground speaker from hidden background loudspeaker prompt injections |
| **EXT-49** | `Redwing` | `Ch16` | Discrete-token graph watermark | `arXiv:2609.33774` | Academic watermarking method (pair with C2PA 2.5) | Third-generation substitution-graph token watermark resisting neural codec laundering |
| **EXT-50** | `PeakNetFP` | `Ch16` | Time-stretch-invariant audio fingerprint | `arXiv:2506.21086` | Academic fingerprinting method (verify code license) | Log-ratio spectral peak triads resisting 0.75× and 1.35× playback speed shifts |
| **EXT-51** | `Latent-Mark` | `Ch16` | Codec-robust latent audio watermark | `arXiv:2603.05310` | Academic watermarking method (audit IP and code) | Embeds second-generation watermarks inside low-frequency perceptual latent manifolds |
| **EXT-52** | `VoicePrivacy` | `Ch16` | Voice anonymization benchmark initiative | `arXiv:2005.01387` / `2601.11846` | Academic challenge protocol (2024/2026 rules) | Standardizes ignorant and adaptive informed attacker evaluation for voice privacy |
| **EXT-53** | `DIFFA-2` | `Ch01 / Ch13 / Ch17` | Practical discrete diffusion audio LLM | `arXiv:2601.23161` | Academic model (uses VRPO; verify weight card) | Masked discrete diffusion audio LLM for parallel unmasking and general audio understanding |
| **EXT-54** | `LLaDA-TTS` | `Ch17` | Masked diffusion TTS and editing | `arXiv:2603.26364` | Academic model (verify weights and corpus terms) | Unifies zero-shot synthesis and in-place speech editing via frozen-context infilling |
| **EXT-55** | `OmniVoice` | `Ch17` | Omnilingual diffusion LM TTS | `arXiv:2604.00688` | Academic model (verify weights and corpus terms) | Single-stage diffusion language model targeting broad multilingual zero-shot TTS |
| **EXT-56** | `Omni-Diffusion` | `Ch17` | Unified multimodal masked diffusion | `arXiv:2603.06577` | Academic model (verify upstream repo license) | Unified masked discrete diffusion backbone for multimodal understanding and generation |
| **EXT-57** | `AudioCALM` | `Ch17` | Continuous autoregressive audio LM | `arXiv:2606.23080` | Academic framework (distinct from text-only CALM) | Continuous latent autoregressive audio generation paired with a one-step flow head |
| **EXT-58** | `FlowEdit` | `Ch17` | Lifelong pronunciation flow editing | `arXiv:2606.20518` | Academic method (verify base model and license) | Associative memory editing for lifelong pronunciation correction in flow-matching TTS |
| **EXT-59** | `MELLE` | `Ch01 / Ch17` | Continuous mel-spectrogram AR TTS | `arXiv:2407.08551` | Academic paper (verify implementation and data) | Replaces discrete codecs with variational Gaussian likelihood and spectrogram flux loss |
| **EXT-60** | `MeanFlowSE` | `Ch18` | One-step (1-NFE) flow speech enhancement | `arXiv:2509.23299` | Academic model (verify code and training corpora) | Generative speech enhancement compressed to a single forward pass via MeanFlow |
| **EXT-61** | `Miipher-2` | `Ch18` | Million-hour offline speech restoration | `arXiv:2505.04457` (Google) | Closed research paper (frozen USM + adapters) | High-throughput universal restoration architecture built for million-hour corpus cleaning |
| **EXT-62** | `Spatial AuT` | `Ch06 / Ch18` | FOA spatial audio encoder | `arXiv:2609.25611` (Qwen3.8-Omni-Flash) | Commercial/research disclosure (verify weights) | Dedicated First-Order Ambisonics encoder preserving directional phase cues |
| **EXT-63** | `Spatial-AST` | `Ch18` | Spatial audio event and DOA encoder | `arXiv:2402.01591` | Academic model (verify code and spatial corpora) | Jointly classifies 3D acoustic events and regresses sound-source direction of arrival |
| **EXT-64** | `ELSA` | `Ch18` | Spatial audio-text contrastive encoder | `arXiv:2409.11369` | Academic model (verify upstream repo and data) | Aligns multichannel spatial acoustic features with directional natural-language captions |
| **EXT-65** | `Sci-Phi` | `Ch18` | Spatial audio LLM descriptor | `arXiv:2510.05542` | Academic model (verify base LLM and training data) | Large language model generating structured spatial descriptions of 3D sound scenes |
| **EXT-66** | `Spatial-Omni` | `Ch18` | FOA multimodal spatial LLM integration | `arXiv:2606.10738` | Academic model (verify upstream repo and base) | Phase-preserving dual-stream FOA injection enabling spatial understanding in omni LLMs |
| **EXT-67** | `SAIL` | `Ch18` | Disentangled spatial audio LLM | `arXiv:2609.34347` | Academic model (verify upstream repo and data) | Disentangles semantic and spatial cues to strengthen 3D localization and QA |
| **EXT-68** | `HLR-LLM` | `Ch18` | Spatial auditory reasoning LM | Spatial audio LLM family (see Ch18) | Academic research reference (verify release status) | Audio language model targeting spatial localization and complex auditory scene reasoning |
| **EXT-69** | `Semantic Hearing` | `Ch18` | Prompted binaural target extraction | `arXiv:2311.00320` | Academic model (verify upstream repo and corpora) | Real-time prompted binaural extraction using shared real masks to preserve sound image |
| **EXT-70** | `TaoAvatar` | `Ch19` | Real-time AR full-body talking avatar | `arXiv:2503.17032` | Academic system (commercial license required) | 11.1 ms latency full-body talking avatar fitting directly inside the EBU R37 window |
| **EXT-71** | `AvatarForcing` | `Ch19` | One-step streaming talking avatar | `arXiv:2603.14331` (related `2601.00664`) | Academic system (audit video base and detectors) | Real-time interactive talking avatar using local-future sliding windows and 1-step flow |
| **EXT-72** | `Wan2.2-S2V` | `Ch19` | Cinema-grade audio-to-video DiT | `arXiv:2508.18621` | Open video family (audit weights and face modules) | 2D video diffusion DiT generating hair motion and upper-body gestures from speech |
| **EXT-73** | `UITron-Speech` | `Ch19` | End-to-end speech-to-GUI agent | `arXiv:2506.11127` | Academic model (verify base and screenshot data) | Combines raw speech instructions and screenshots to predict GUI actions end to end |
| **EXT-74** | `GR00T N1` | `Ch19` | Open humanoid robot VLA foundation | `arXiv:2503.14734` (NVIDIA) | NVIDIA Open Model License (review clauses) | Dual-system vision-language-action foundation model for generalist humanoid robots |
| **EXT-75** | `VITA-E` | `Ch19` | Concurrent embodied multimodal LM | `arXiv:2510.21817` | Academic model (verify upstream repo and data) | Embodied interaction framework supporting concurrent seeing, hearing, speaking, and acting |
| **EXT-76** | `Audio-VLA` | `Ch19` | Contact-audio robot VLA framework | `arXiv:2511.09958` | Academic framework (verify physical safety gates) | Adds occluded contact-sound perception into vision-language-action manipulation policies |
| **EXT-77** | `ListenVLA` | `Ch19` | Audio-conditioned robot manipulation | `arXiv:2610.16313` | Academic framework (verify repo and safety gates) | Conditions robotic manipulation policies directly on ambient and spoken audio cues |
| **EXT-78** | `SocialVLA` | `Ch19` | Human-reaction failure detection gateway | `arXiv:2610.02360` | Academic framework (verify repo and safety gates) | Detects robotic execution failures in real time from human vocal and social reactions |
| **EXT-79** | `VoiceGuard` | `Ch19` | Wheelchair assistive E-stop LLM-VLA | `arXiv:2611.19984` | Academic system (assistive safety certification required) | Audio-native LLM-VLA providing millisecond voice emergency stops for assistive arms |
| **EXT-80** | `DolphinGemma` | `Ch20` | Marine dolphin bioacoustics model | Google marine bioacoustics research (see Ch20) | Research aid (Gemma family; not natural translation) | 400M marine acoustics sequence model assisting analysis of spotted dolphin whistles |
| **EXT-81** | `animal2vec` | `Ch20` | Rare-event animal bioacoustics SSL | `arXiv:2406.01253` | Open academic model (audit bioacoustics data terms) | Raw-audio self-supervised Transformer tailored for sparse wild animal vocalizations |
| **EXT-82** | `BirdMAE` | `Ch20` | Avian bioacoustics masked autoencoder | `arXiv:2504.12880` | Open academic model (audit code and BirdSet terms) | Spectrogram masked autoencoder pretrained on large-scale BirdSet avian recordings |
| **EXT-83** | `BirdSet` | `Ch11 / Ch20` | Large-scale avian bioacoustics benchmark | `arXiv:2403.10380` | Specialized bioacoustics corpus (isolate from general pool) | Standardized open benchmark for cross-region avian sound classification |
| **EXT-84** | `AVEX` | `Ch20` | Animal vocalization encoding benchmark | `arXiv:2508.11845` | Open academic benchmark (verify upstream repo) | Evaluates self-supervised and supervised encoders across diverse animal vocalizations |
| **EXT-85** | `DCASE NA-BEATs` | `Ch20` | Industrial anomaly sound encoder | DCASE Task 2 lineage (`2406.07250` / `2606.01578`) | Academic challenge method (verify pretrained weights) | Domain-adapted BEATs approach for unsupervised machine anomalous sound detection |
| **EXT-86** | `FD-LLM` | `Ch20` | Machine fault diagnosis LLM | `arXiv:2412.01218` | Academic model (target-domain calibration required) | Maps acoustic and vibration signatures into an LLM space for fault diagnosis |
| **EXT-87** | `AeroGPT` | `Ch20` | Aero-engine bearing fault audio LM | `arXiv:2506.16225` | Academic model (safety-critical offline verification) | Transfers large audio models to detect early aero-engine bearing fault signatures |
| **EXT-88** | `Project Euphonia` | `Ch20` | Atypical speech accessibility ASR | `arXiv:2409.09190` (Google) | Accessibility research (strict clinical/ethics gating) | Personalized ASR research program serving dysarthric and atypical speech speakers |

---

<a name="sec-3"></a>

## 3. Four-Layer Open-Source License Audit and 29 Traps (`L01`–`L29`, `[A-Source Verified]` / `[B-Official Docs & Paper]`)

Checking only a GitHub root `LICENSE` badge invites compliance failures. [`SOURCES.lock.json`](../SOURCES.lock.json) and its sparse fetcher [`upstream/fetch_upstreams.py`](../upstream/fetch_upstreams.py) audit four layers across every tracked repository: **code license × weight license × upstream training data inheritance × bundled third-party dependencies**.

<a name="sec-3-1"></a>

### 3.1 Five-Tier Fetch Policy in `SOURCES.lock.json` (278 Pinned Repositories)

[`SOURCES.lock.json`](../SOURCES.lock.json) (`schema_version: 2.1`, `verified_date: 2026-12-25`) pins **278 repositories** across Cat 1–Cat 9, 100% locked to 40-char commit SHAs with zero HTTP 404 entries. Representative pinned repositories include `DualCodec`, `Voxtral-Mini-4B-Realtime-2602`, `DAPO`, `Dr. GRPO`, `AudioSAE`, `JALMBench`, `tau2-bench`, `SACRED-Bench`, `SARSteer`, and `GTCRN` (browse interactively in the [Ecosystem Dashboard](../../../../site_en/ecosystem.html#tab-license) and [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md)). Sparse checkout permits **210 repos** by default (`206` permissive + `4` weak copyleft) and isolates **68 repos**: **2 `strong_copyleft`** (`Plachtaa/seed-vc` GPL-3.0 and `unslothai/unsloth` AGPL-3.0 Studio/CLI, requiring `--allow-copyleft`) and **66 `non_commercial_research`** (requiring `--allow-non-commercial`), alongside `closed_api_metadata_only`.

Separate read-only code checkout from production deployment: `Amphion` and `LivePortrait` have MIT code, yet shipping their pretrained `Emilia` weights (`L05`) or default `InsightFace` detector (`L11`) still triggers non-commercial restrictions.

<a name="sec-3-2"></a>

### 3.2 Three Major Commercial-Clean Corrections (Not Non-Commercial)

1. **`NVIDIA Streaming Sortformer v2 / v2.1` & `Canary-Qwen-2.5B`**: `v2` and `Canary-Qwen-2.5B` use **`CC-BY-4.0`**, and `v2.1` uses the **`NVIDIA Open Model License`**—all commercially permissible (only legacy offline `Sortformer v1` and `Canary v1` were `CC-BY-NC-4.0`).
2. **`pyannote/speaker-diarization-3.1` & `community-1`**: `3.1` is **`MIT`** and `community-1` is **`CC-BY-4.0`**. Hugging Face token gating tracks acceptance and **does not make weights non-commercial**.
3. **`Emilia-YODAS` (`2501.15907`, 114k+ h)**: Licensed under **`CC-BY-4.0`**. Isolating it from original non-commercial `Emilia` shards yields a clean commercial TTS corpus.

<a name="sec-3-3"></a>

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

<a name="sec-3-4"></a>

### 3.4 Global Audio AI Compliance and Labeling Regulatory Timeline (7 Statutes incl. `REG-04 CA SB 1000`, Synced with `V4 Ch28` / Legacy Ch16 §16.5.3)

The table below tracks all **7 cross-jurisdiction audio AI compliance and provenance statutes** referenced in `V4 Ch28` / legacy Chapter 16 (as of `2026-12-25`, including California `CA SB 1000` repealing SB 942's `1M` MAU floor, aligned with `codes/chapters/ch17/core/privacy_fingerprint.py`, `G37`, and `Sim-13`). It compiles via `scripts/site_data_bundle.py` into the regulatory schedule panel at the bottom of **[Ecosystem Dashboard (`ecosystem.html#tab-license`)](../../../../site_en/ecosystem.html#tab-license)**. This quick reference is engineering guidance rather than formal legal advice; pending bills explicitly preserve legislative status without inventing unverified statute numbers.

| ID | Jurisdiction | Statute & Key Clauses | Status & Effective Dates | Core Audio AI Obligations & Scope | Engineering Action |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **REG-01** | European Union (EU) | `EU AI Act` (Regulation (EU) 2024/1689, Art. 5 & Art. 50) | **In Force** (Art. 5: `2025-02-02`; Art. 50 guidelines: `2026-07-20`; Art. 50 in force: `2026-08-02`; legacy grace ended: `2026-12-02`) | Art. 5 bans workplace and education emotion recognition; Art. 50(1) mandates AI disclosure for interactive voice agents; Art. 50(2) requires machine-readable provenance marks on synthetic audio | Disable paralinguistic emotion inference in workplace/education paths; disclose AI identity at call onset; pair C2PA 2.5 metadata with codec-robust watermarks |
| **REG-02** | China (CN) | `China GB 45438-2025` (Mandatory National Standard for AI-Generated Content Labeling Measures) | **In Force** (`2025-09-01` effective) | Covers AI-generated synthetic speech and audiovisual media, mandating both explicit user notices and implicit file-level metadata labels resistant to tampering | Ship explicit voice/UI notices together with GB 45438-2025 implicit metadata; test downstream transcoders and CDNs to ensure metadata survives |
| **REG-03** | United States Federal (US Federal) | `FCC TCPA` (AI Voice Outbound Ruling & Revocation Rules) | **In Force** (AI voice ruling: `2024-02-08`; 10-business-day revocation rule: `2025-04-11`) | Classifies AI-synthesized outbound voice calls under TCPA artificial or prerecorded voice rules requiring prior express consent (`USD 500–1,500` statutory damages per call) and revocation by any reasonable means | Verify prior express consent logs before every outbound call; enforce opt-out via any reasonable method within 10 business days with audit logs |
| **REG-04** | California, US (US California) | `CA SB 1000` (amending SB 942 / AB 853) & `AB 2602` | **Enacted / In Force** (AB 2602: `2025-01-01`; SB 942/AB 853: `2026-08-02`; SB 1000 signed `2026-09-30`, repealing `1M` MAU floor) | SB 1000 repeals SB 942's `1M` MAU exemption so generative audio providers serving California must supply a free public detector and latent provenance disclosure; AB 2602 restricts broad unrepresented digital voice-replica contract clauses | Provide a free public watermark verification portal (such as `SynthID.com` or equivalent) and latent provenance at all scales; require explicit scoped rights for voice replicas |
| **REG-05** | Illinois, US (US Illinois) | `Illinois BIPA` (740 ILCS 14 §15, amended by `SB 2979`) | **In Force** (enacted `2008`; SB 2979 effective `2024-08-02`) | Protects voiceprints as biometric identifiers requiring written retention/destruction notice and written release; SB 2979 limits identical repeated collection to one accrual per aggrieved person | Store voiceprints only when necessary with written release and purge schedules; otherwise run on-device McAdams or neural voice anonymization before cloud upload |
| **REG-06** | Tennessee, US (US Tennessee) | `Tennessee ELVIS Act` (Ensuring Likeness Voice and Image Security Act) | **In Force** (`2024-07-01` effective) | Explicitly adds voice and AI voice replicas to state publicity-rights protection, imposing liability for unauthorized commercial voice use or tools primarily built to clone voices without authorization | Enforce rights-holder authorization and speaker allowlists for commercial zero-shot voice cloning; block open unauthenticated third-party voice cloning |
| **REG-07** | United States Federal (US Federal) | `US Federal NO FAKES Act` (S.4591 / H.R.8915 legislative track) | **Pending (Not Enacted)** (passed Senate Judiciary `2026-06-18`; pending full Congressional action as of `2026-12-25`) | Proposes a federal right over digital voice/visual replicas with DMCA-style notice-and-takedown workflows; tracked as a compliance advisory rather than enacted law | Prepare voice-rights verification, speaker blocklists, and rapid notice-and-takedown ticket hooks while tracking final Congressional status |

![Real-time audio defense-in-depth safety guardrails and neural voice anonymization loops](../../../../figures_en/svg/svg_arch_hb06_safety_guardrails_privacy.svg)

Alongside the regulatory timeline, the diagram outlines two pre-launch engineering defenses. The upper loop stacks four real-time safety layers—`CADV` source separation against ambient injection, `AudioGuard` logical-OR audio-text blocking, `SARSteer` inference-time activation steering, and speaker allowlist checks—routing any violation directly to a fail-closed mute or refusal bus. The lower loop contrasts zero-model `McAdams` LPC pole-angle warping $\phi'$ (preserving glottal excitation) against modern `VoicePrivacy` three-way content/timbre/prosody neural resynthesis, which sustains higher anonymization EER against informed attackers.

> **Failure boundary**: Deploying safety classifiers solely on post-ASR text while omitting `CADV`/`AudioGuard` acoustic filters—or relying on a single fixed `McAdams` coefficient against informed attackers—leaves cross-modal prompt injections and adaptive voiceprint recovery unblocked.

---

<a name="sec-4"></a>

## 4. Citation Verification and Maintainer Governance Pointer

All active citations are guarded automatically by [`scripts/verify_arxiv_ids.py`](../../../../scripts/verify_arxiv_ids.py) against [`schema/arxiv_verified_allowlist.json`](../../../../schema/arxiv_verified_allowlist.json) (897 verified allowlist entries building on the 831 core titles in [`reports/reference_titles.json`](../../../../reports/reference_titles.json)). Always confirm primary PDF versions and table numbers rather than copying arXiv IDs from secondary summaries.

> **Maintainer Governance Ledger**: The **21 manifest-banned arXiv IDs (plus 3 R8 additions totaling 24), 6 retired acronyms, high-confusion paper corrections, technical specification disambiguations, and 18 upstream repo migrations** live exclusively in **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md#english)**, guarded automatically by `scripts/verify_arxiv_ids.py --check`, `scripts/audit_fact_preservation.py`, and `scripts/style_lint.py`.

---

## Further Navigation

- Interactive leaderboards, **269 active datasets and benchmarks (144 corpora + 125 active benchmarks + `B46` tombstone)**, **278 pinned repos**, and three-track cost calculator: **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-sota)** (rendered from [`schema/datasets_benchmarks_ssot.json`](../../../../schema/datasets_benchmarks_ssot.json), [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json), and [`SOURCES.lock.json`](../SOURCES.lock.json)).
- One-command CLI for 15 flagship benchmarks and 60 recipes: [`codes/recipes/eval_bench.py`](../../../recipes/eval_bench.py) and [`assets/eval_recipes/benchmarks_cli.json`](../../../../assets/eval_recipes/benchmarks_cli.json).
- Evaluation math, Four Red Lines, corpora, and regulatory chapters: `V5 Ch29–34` ([`29_corpora-asr-dialects-speaker.md`](../../../../chapters_en/29_corpora-asr-dialects-speaker.md)–[`34_benchmarks-tracks-6-7-hardcases.md`](../../../../chapters_en/34_benchmarks-tracks-6-7-hardcases.md)), `V4 Ch27–28` ([`27_audio-llm-safety-guardrails.md`](../../../../chapters_en/27_audio-llm-safety-guardrails.md), [`28_forgery-localization-watermarks.md`](../../../../chapters_en/28_forgery-localization-watermarks.md)), plus legacy [Chapter 15](../../../../chapters_en/15_evaluation-benchmarks-selection.md) ([`fig128`](../../../../figures_en/fig128_concept_four_eval_redlines.png), [`fig129`](../../../../figures_en/fig129_concept_selection_decision_tree.png), [`fig160`](../../../../figures_en/fig160_ch14_bt_elo_ci_fad_inf.png)) and [Chapter 16](../../../../chapters_en/16_safety-watermarking-privacy.md).
- Companion benchmark authority and governance docs: [`docs/benchmark-sources.md`](../../../../docs/benchmark-sources.md#english), [`docs/source-authority.md`](../../../../docs/source-authority.md#english), [`docs/evidence-review.md`](../../../../docs/evidence-review.md#english), and [`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md#english).
