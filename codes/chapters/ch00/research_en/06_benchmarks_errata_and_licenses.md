# Handbook 06: Master Datasets & Benchmarks Catalog, Closed-Source Technical Reports, Four-Layer License Traps & Forensic Errata Ledger (HB-06)

🌐 [简体中文](../research/06_benchmarks_errata_and_licenses.md) ｜ **English**

> **Handbook Scope & Information Cutoff (`2026-12-08`)**: Companion to Chapters 14, 17, and the book-wide data and selection architecture, pinned to the **`2026-12-08`** verification cutoff. Consolidates five canonical reference assets: **§0 60-Second Beginner Quick-Card**, strict single-entity catalogs of **§1A 88 Master Datasets** and **§1B 88 Master Benchmarks**, **§2 10 Closed-Source Families (17 Systems) & 2026-12 Quantitative Snapshots**, **§3 Four-Layer License Audit (`L01`–`L25`)** tied to [`SOURCES.lock.json`](../SOURCES.lock.json), and **§4 Forensic Errata & 21-ID Permanent CI Denylist**.
>
> **Evidence.** The [index](README.md) distinguishes source code from reports and documentation. A matching identifier locates a publication. Check the cited table, version and protocol for each claim. Unreported results are marked `—`.

---

## 0. 60-Second Beginner Quick-Card: Top-10 SOTA, Must-Know Benchmarks & Commercial-Safe Selection (`2026-12-08`)

Readers jumping in from Chapter 14 do not need to scan 176 catalog rows first. Use the three cards below to lock in **anti-saturation benchmarks, commercially clean open anchors, Top-10 must-know assets, and license red/yellow/green lights** within 60 seconds, then jump by ID to the full ledgers.

### 0.1 Six-Track 60-Second Selection Quick-Card (Synced to `2026-12.json`)

| Track | Primary Anti-Saturation Benchmarks | Commercially Clean Open Anchors (Apache-2.0 / MIT / CC-BY) | Closed-Source Ceiling | First Pitfall to Avoid |
| :--- | :--- | :--- | :--- | :--- |
| **ASR Transcription** | Open ASR (2026 9-set w/ `URGENT24`) + ZH 4-set | `Cohere Transcribe 2`, `Granite 5.0 TurboCTC`, `Qwen3-ASR-1.7B`, `Parakeet-TDT v2/v3` | `Voxtral Transcribe 3` / `Scribe v3` | Separate the original eight sets, June seven sets and December nine sets |
| **Zero-Shot TTS** | `Seed-TTS-Eval` + `CV3-Eval` + `TTSDS2` | `Qwen3-TTS-12Hz-1.7B`, `CosyVoice 3`, `Kokoro-82M` | `MiniMax Speech 2.6` / `Eleven v4` | Avoid original Emilia NC weights (`L05`); report `SIM-o` only |
| **Neural Codecs** | `LibriSpeech test-clean` + `MUSHRA` | `MOSS-Audio-Tokenizer`, `Qwen-TTS-12Hz`, `Mimi`, `NeuCodec` | — | Lock identical bitrate and strict causal latency (e.g., 80 ms) |
| **Audio Reasoning** | `MMAU-Pro` + `MMAR` + `HalluAudio` | `Qwen3-Omni-30B-A3B`, `Fun-Audio-Chat-30B-A3B`, `MiniCPM-o 4.5` | `Qwen3.5-Omni-Plus` / `Gemini 3.1 Pro` | Tag `MMAU v05.15.25` split version and run text-only ablation |
| **Full-Duplex / Agent** | `Full-Duplex-Bench v3` + $\tau^3$-Voice | `MiniCPM-o 4.5` + `Pipecat` + `Silero VAD v5` + `Smart-Turn v3` | `gpt-live-1.1` / `gemini-4-live` / `Ava Zero` | Report PF by task |
| **AV / Enhancement** | `WorldSense` + `Daily-Omni` + `URGENT 2026` | `Qwen3-Omni`, `UniPASE` (SE), `AudioSeal`/`WavMark` (MIT watermarks) | `Gemini 3.1 Pro` / `SeedRealtime` | Never mix `Video-MME` `w/ audio`, `w/o sub`, and `w/ sub` |

### 0.2 Beginner Top-10 Commercially Clean Corpora & Top-10 Anti-Saturation Benchmarks

| IDs | Top-10 Commercially Clean Corpora (See §1A) | IDs | Top-10 Anti-Saturation Benchmarks (See §1B) |
| :--- | :--- | :--- | :--- |
| `D01` / `D03` | **YODAS v3** (1.1M h 48 kHz CC-BY-3.0) & **Granary** (ASR ~643k h / AST ~351k h, non-additive, 25 EU langs, CC-BY-3.0/4.0) | `B50` / `B67` | **Open ASR 9-Set (w/ `URGENT24`)** & **URGENT 2026 SE Challenge** (replaces VoiceBank) |
| `D07` / `D11` | **LibriHeavy** (50k h punctuated CC-BY-4.0) & **Common Voice v25** (290 langs CC0) | `B02` / `B03` | **MMAU-Pro** (49 skills) & **MMAR** (4-layer deep acoustic reasoning, ceiling-resistant) |
| `D15` / `D24` | **AISHELL-1** (Apache-2.0 Mandarin) & **LibriTTS-R/P** (24 kHz CC-BY-4.0 clean TTS) | `B06` / `B07` | **HalluAudio** (tri-modal hallucinations) & **VoiceGiraffe** (113 h hour-scale long audio) |
| `D21` / `D40` | **Emilia-YODAS** (114k h CC-BY-4.0, isolate original) & **DuplexChat** (415k h MIT manifest, no audio redistributed) | `B10` / `B38` | **Audio MultiChallenge** (multi-turn spoken memory) & **Full-Duplex-Bench v3** (barge-in + tools) |
| `D51` / `D57` | **UltraVoice** (830 h MIT style dialogue) & **FSD50K** (self-hosted events, filter NC clips) | `B44` / `B61` | **$\tau^3$-Voice** (policy-strict voice agents) & **TTSDS2** (5-axis distance $\rho=0.67$, plus `B71` ASVspoof 5) |

**Budgeting audio hours.** D11 (Common Voice v25.0) reports 41,792 total hours and 28,377 validated hours. Only 67.9% enter a validated-only estimate. D40 indexes 415,357 hours but ships no audio. Count zero delivered hours for the manifest alone.

### 0.3 30-Second Commercial Compliance Traffic-Light Check (4 Layers: Code × Weights × Data × Embedded Deps)

> **30-Second Pre-Launch Rule**: A root `MIT` or `Apache-2.0` badge covers code only; commercial launches must clear all four layers (full `L01`–`L25` ledger in §3.3).
>
> - **Green Light (Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0)**: `Qwen3-ASR-1.7B`, `Parakeet-TDT v2/v3`, `Canary-Qwen-2.5B`, `Cohere Transcribe 2`, `Granite 5.0 TurboCTC`, `Qwen3-TTS-12Hz`, `CosyVoice 3`, `NeuCodec`, `Mimi`, `Qwen3-Omni-30B-A3B`, `Streaming Sortformer v2`, `pyannote 3.1` (HF-gated commercial OK), `Silero VAD v5`, `Smart-Turn v3`, `AudioSeal`/`WavMark`/`SilentCipher`, `Emilia-YODAS` (isolated from original), `DuplexChat` (MIT manifest only; clear source audio), `UltraVoice`.
> - **Yellow Light (Check ARR / DAU / Framework / Geo / Subset Caps)**: `Gemma 4` (only `E2B`/`E4B`/`12B Unified` support native audio, `L02`), `LFM2/3` (`<=$10M` revenue, `L15`), `Stable Codec/Audio` (`<$1M ARR`, `L17`), `Baichuan-Omni-1.5` (`<1M DAU`, `L10`), `livekit/turn-detector` (LiveKit-bound, `L07`), `HunyuanVideo-Foley` (excludes EU/UK/KR, `L18`), `sam-audio` (SAM License, `L13`).
> - **Red Light (Blocked for Commercial Use — NC / Strong Copyleft / No LICENSE)**: Original `Emilia` 101k tainted weights (`F5-TTS`/`Spark-TTS`/`X-Codec 2.0`/`LLaSE-G1`, `L05`), `Voxtral-4B-TTS` (EARS NC, `L03`), `Qwen2.5-Omni-3B` (`L01`), `WenetSpeech`/`Expresso`/`EARS`/`AudioSkills-XL` (`L24`), `Seed-VC` (`GPL-3.0` strong copyleft, `L23`), `Unsloth Studio UI` (`AGPL-3.0`, `L09`), `LivePortrait` default `InsightFace` (`L11`), `asvspoof5`/`dynamic-superb` (no root LICENSE, `L14`).

---

## 1A. Master Datasets Encyclopedia: Speech, Audio & Omni Corpora (Strict 1-Entity-Per-Row, `[B-Official Docs & Paper]`)

To eliminate license bleed and citation mis-mapping caused by bundled rows, every corpus below occupies **strictly one row per entity**. The catalog covers **88 verified corpora** across five domains, unpacking all 54 core flagship corpora and every domain-specific companion dataset.

### 1A.1 ASR, Speech Translation & Massive Speech Pre-Training Corpora (19 Corpora)

| ID | Corpus Name | Verified Citation / URL | Scale (Hours / Clips / Langs & SR) | Domain & Annotations | Exact License & Commercial Boundary | Pitfalls, Contamination & Drift Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **D01** | **YODAS v3** | `arXiv:2609.29448`; HF `espnet/yodas3` | **1,100,000+ h**; **147 langs**; **48 kHz** stereo/multi-ch | Multilingual ASR, SSL, full-band TTS & codec pre-training from CC YouTube | **CC-BY-3.0** (commercial OK w/ attribution; verify YouTube takedowns) | Major leap over 16 kHz mono v1; noisy auto-subs persist on tail languages |
| **D02** | **YODAS v1 / v2** | `arXiv:2406.00899` (ASRU 2023); HF [espnet/yodas](https://huggingface.co/datasets/espnet/yodas) | **>500,000 h** in the paper / **369,510 h** in the HF user-uploaded and automatic caption subset, 149 languages, 16 kHz | CC web-video speech + transcripts; upstream source of `Emilia-YODAS` | **CC-BY-3.0** (commercial OK w/ attribution) | The manual tag denotes user uploads and does not guarantee human transcription |
| **D03** | **Granary** (NVIDIA) | `arXiv:2505.13404`; HF [nvidia/Granary](https://huggingface.co/datasets/nvidia/Granary) | Task totals from the data card, **~643k h** of ASR (25 languages) and **~351k h** of translation into English (24 source languages) | Large-scale multilingual ASR + AST powering `Canary-1B-v2` and `Parakeet-v3` | **CC-BY-3.0** for YODAS-Granary, **CC-BY-4.0** for MOSEL. Check original audio separately | A clip can serve multiple tasks. Summing task hours does not count unique audio |
| **D04** | **VoxPopuli** | `arXiv:2101.00390`; GH [facebookresearch/voxpopuli](https://github.com/facebookresearch/voxpopuli#license) | **~400k h** raw / **1.8k h** ASR / **17.3k h** S2ST; 23/16/15 langs; 16 kHz | European Parliament speeches, accented ASR, SSL, simultaneous interpreting | **CC0** data, **CC-BY-NC-4.0** code and pretrained models. Check Parliament terms for raw recordings | Formal parliamentary speech. Check for test overlap when training for Open ASR |
| **D05** | **Libri-Light** | `arXiv:1912.07875`; GH `facebookresearch/libri-light` | **~60,000 h** unlabeled (`small`/`medium`/`large`); EN; 16 kHz | Unsupervised SSL speech pre-training (`wav2vec 2.0`, `HuBERT`, `WavLM`) | **CC-BY-4.0** (LibriVox public-domain audio; commercial OK) | Clean read audiobooks only; lacks spontaneous disfluencies and speaker overlap |
| **D06** | **MLS** | `arXiv:2012.03411`; OpenSLR `SLR94` | **~50,500 h** (44.5k EN + 6k 7 EU langs); 8 EU langs; 16 kHz | Multilingual ASR, TTS pre-training, ASVspoof 5 bona fide speech base | **CC-BY-4.0** (commercial OK) | 88% English skew; read-speech register diverges from spontaneous dialogue |
| **D07** | **LibriHeavy** | `arXiv:2309.08105`; GH `k2-fsa/libriheavy` | **~50,000 h** (500h / 5k h / 50k h splits); EN; 16 kHz | Long-context ASR & TTS preserving **casing, punctuation, and prior text** | **CC-BY-4.0** (commercial OK) | Supersedes legacy LibriSpeech for modern cased/punctuated long-context training |
| **D08** | **LibriSpeech** | Panayotov et al., ICASSP 2015; `SLR12` | **~960–1,000 h** (`clean` / `other`); EN; 16 kHz | Canonical read-speech ASR & codec reconstruction (`test-clean`) | **CC-BY-4.0** (commercial OK) | **`test-clean` ASR is saturated (<1.5% WER)**; retain only for codec/resynthesis sanity checks |
| **D09** | **LibriSpeech-PC** | `arXiv:2310.02943`; OpenSLR `SLR145` | 873.84 h across the retained training splits; EN; 16 kHz | LibriSpeech transcripts restored with full punctuation and capitalization | **CC-BY-4.0** (commercial OK) | Dedicated evaluation set for end-to-end ASR punctuation and casing recovery |
| **D10** | **The People's Speech** | `arXiv:2111.09344` (NeurIPS 2021 D&B); MLCommons | **~30,000+ h** aligned speech; EN (diverse domains); 16 kHz | Multi-domain English ASR from hearings, podcasts and archive.org | **CC-BY-4.0 AND CC-BY-SA-4.0** (**NOT CC0**) | Track attribution and licenses by subset. Check ShareAlike terms before distributing adapted material |
| **D11** | **Mozilla Common Voice** | `arXiv:1912.06670`; Mozilla Data Collective (v25.0+) | [Scripted Speech v25.0](https://github.com/common-voice/cv-dataset/blob/main/datasets/scripted-speech/CHANGELOG.md) covers **41,792 h** total, **28,377 h** validated, 290 languages | Crowdsourced read ASR, LID, demographic fairness, `Seed-TTS-Eval` EN source | **CC0-1.0 Universal (Public Domain — commercial OK)** | Track collected and validated hours separately by release. Recording devices vary widely |
| **D12** | **GigaSpeech (v1)** | `arXiv:2106.06909`; GH `SpeechColab/GigaSpeech` | **40,000 h** in total, including **10,000 h** of high-quality labeled audio (XS–XL), EN, 16 kHz | Multi-domain podcasts, audiobooks, and YouTube ASR | Scripts **Apache-2.0**; **underlying audio is non-commercial / academic** | `test` split sits on HF Open ASR; exclude test split and verify audio rights before commercial use |
| **D13** | **GigaSpeech 2** | `arXiv:2406.11546`; HF [speechcolab/gigaspeech2](https://huggingface.co/datasets/speechcolab/gigaspeech2) | 28,338.7 h of raw transcripts, including **22,015 h** of refined pseudo-labels; **TH, ID, VI**; 16 kHz | Low-resource Southeast Asian ASR via automated scraping & refinement | Data card restricts use to noncommercial research and education. Check audio rights separately | Closes SEA gaps left by Whisper/MLS; raw split contains pseudo-label noise |
| **D14** | **WenetSpeech** | `arXiv:2110.03370`; GH `wenet-e2e/WenetSpeech` | **10,000+ h** strong + 2,400 h weak + 10k h unlabeled; ZH; 16 kHz | Mandarin 10-domain web video, podcast & meeting ASR (`Test_Net`/`Test_Meeting`) | [Project terms](https://wenet-e2e.github.io/WenetSpeech/) link to **CC-BY-4.0** and specify noncommercial download purposes | Audio rights remain with the original owners. Verify permissions separately |
| **D15** | **AISHELL-1** | `arXiv:1709.05522`; OpenSLR `SLR33` | **178 h** (400 speakers); ZH; 16 kHz | Quiet indoor studio read Mandarin ASR | **Apache-2.0 (commercial OK)** | Unpacked from AISHELL-2/4; CER <1% is near saturation |
| **D16** | **AISHELL-2** | `arXiv:1808.10583`; official AISHELL request | **1,000 h** of clean read Mandarin in the iOS subset released with the paper | Read Mandarin ASR and industrial recognition pipelines | **Non-commercial academic research only** | Never bundle commercial clearance with AISHELL-1 |
| **D17** | **AISHELL-4** | `arXiv:2104.03603`; OpenSLR `SLR111` | **120 h** (8-channel mic array); ZH; 16 kHz | Far-field overlapping multi-speaker meeting ASR & diarization | [OpenSLR 111](https://www.openslr.org/111/) **CC-BY-SA-4.0** | Preserve channels and meeting splits for separation and diarization. Check ShareAlike terms for adaptations |
| **D18** | **CoVoST 2** | `arXiv:2007.10310`; GH `facebookresearch/covost` | **~2,880 h** (21→EN & EN→15); 22 langs; 48 kHz (Common Voice) | Massively multilingual Speech-to-Text Translation (AST) | Translations **CC-BY-4.0** + audio **CC0** (commercial OK) | Canonical ID is `2007.10310` (not `fairseq S2T`); read-speech register |
| **D19** | **CVSS (-C & -T)** | `arXiv:2201.03713`; GH `google-research-datasets/cvss` | **~1,900 h** per version, 21 languages into English, including shared source speech | Direct S2ST: `-C` canonical target voice / `-T` transferred speaker voice | [CVSS](https://github.com/google-research-datasets/cvss) uses **CC-BY-4.0**. Check Common Voice sources separately | Synthetic English targets lack natural spontaneous prosody |

### 1A.2 TTS, Voice Cloning, Expressive Speech & Paralinguistics Corpora (20 Corpora)

| ID | Corpus Name | Verified Citation / URL | Scale (Hours / Clips / Langs & SR) | Domain & Annotations | Exact License & Commercial Boundary | Pitfalls, Contamination & Drift Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **D20** | **Emilia (Original 101k)** | `arXiv:2407.05361`; HF [amphion/Emilia-Dataset](https://huggingface.co/datasets/amphion/Emilia-Dataset) (`Emilia` split) | **101,654 h**; 6 langs (EN/ZH/DE/FR/JA/KO); **24 kHz** | In-the-wild spontaneous speech cleaned via 6-stage `Emilia-Pipe` for TTS | **CC-BY-NC-4.0** (original Emilia split) | Record the training split and review downstream model terms separately (see L05) |
| **D21** | **Emilia-YODAS** | `arXiv:2501.15907`; HF [amphion/Emilia-Dataset](https://huggingface.co/datasets/amphion/Emilia-Dataset) (`Emilia-YODAS`) | **~113.9k h** (215.6k h across Emilia-Large), 6 languages, **24 kHz** | `Emilia-Pipe`-cleaned YODAS2 CC YouTube speech for zero-shot TTS | **CC-BY-4.0** (Emilia-YODAS split only) | The bundle includes original Emilia. Check licenses and audio rights by split |
| **D22** | **Emilia2** | `arXiv:2611.13614` | **229,000 h**; multilingual. Sources below 24 kHz are excluded. Selected recordings are decoded as 44.1 kHz mono | Controllable **long-form & multi-speaker dialogue** speech + `Emilia2-Pipe` | Pipeline code **Apache-2.0**; **Dataset CC-BY-NC-4.0** | Solves Emilia v1 short-utterance (<30 s) ceiling, yet dataset remains non-commercial |
| **D23** | **WenetSpeech4TTS** | `arXiv:2406.05763`; HF `Wenetspeech4TTS` | **12,800 h** (Premium 945h / Standard 4k / Basic 7.2k); ZH; 16–24 kHz | Quality-tiered Mandarin TTS corpus derived from WenetSpeech | **CC-BY-NC-4.0 (non-commercial)** | Inherits WenetSpeech NC boundary; useful academic reference for DNSMOS tiering |
| **D24** | **LibriTTS / -R / -P** | `1904.02882` / `2305.18802` (-R) / `2406.07969` (-P); `SLR60`/`SLR141` | **~585 h** (2,456 speakers); EN; **24 kHz** | Clean sentence-split TTS; `-R` Miipher-restored; `-P` natural-language style prompts | **CC-BY-4.0 (commercial OK)** | Gold-standard commercial-clean TTS/codec base; lacks spontaneous emotion & fillers |
| **D25** | **AISHELL-3** | `arXiv:2010.11567`; OpenSLR `SLR93` | **~85 h** (88,035 utts, 218 speakers); ZH; **44.1 kHz** | Studio high-fidelity multi-speaker Mandarin TTS with pinyin & prosody | [OpenSLR 93](https://www.openslr.org/93/) **Apache-2.0** | Studio read speech; speaker diversity much smaller than 100k+ h zero-shot sets |
| **D26** | **LJSpeech** | Keith Ito (2017); `keithito.com/LJ-Speech-Dataset` | **~24 h** (13,100 clips, 1 female speaker); EN; 22.05 kHz | Single-speaker public-domain non-fiction audiobooks | **Public Domain (commercial OK)** | **[Historical / Sanity Baseline Only]** Too small for zero-shot TTS; toy vocoder debugging only |
| **D27** | **CSTR VCTK (v0.92)** | Yamagishi et al., Univ. Edinburgh (2019) | **~44 h** (~110 speakers, ~400 utts/spk); EN multi-accent; **48 kHz** | Multi-accent studio speech for VC, speaker verification, ASVspoof 2019/2021 bona fide | **CC-BY-4.0** (some mirrors ODC-BY-1.0) | Clean studio silence bias caused ASVspoof 2019 detectors to collapse in the wild |
| **D28** | **Expresso** (Meta) | `arXiv:2308.05725`; HF `ylacombe/expresso` | **~47 h** (~40 h read + improvised, 4 actors); EN; **48 kHz** | 26 expressive styles (whisper, laugh, sad, singing, etc.) + dyadic improv | **CC-BY-NC-4.0 (non-commercial)** | Only 4 speakers; high acoustic quality for academic expressive SFT |
| **D29** | **EARS** (Meta) | `arXiv:2406.06185`; GH `facebookresearch/ears_dataset` | **100 h** anechoic speech (107 speakers); EN; **48 kHz** | Studio anechoic freeform speech, 22 emotions, whispering, shouting, non-verbals | **CC-BY-NC-4.0 (non-commercial)** | **Direct NC taint source** (triggered NC status on `Voxtral-4B-TTS-2603`) |
| **D30** | **ParaSpeechCaps** | `arXiv:2503.04713` (EMNLP 2025); HF | The v2 paper reports **282 h** of human labels (PSC-Base) and **2,427 h** of automatic labels (PSC-Scaled), EN | **59 style tags** captioned in natural language for style-prompted TTS | Code **MIT**; **Dataset & models CC-BY-NC-SA-4.0** | Double NC-SA commercial restriction; flagship Parler-TTS lineage corpus |
| **D31** | **SynParaSpeech** | `arXiv:2509.14946` (ICASSP 2026) | **118.75 h** timestamped Chinese conversational speech | Automated synthesis of sighs, throat clearing, laughter, pauses, gasps, tsks | Open research (verify release card) | **Standalone row**: previously mis-mapped to `NonSpeech7k`; distinct corpus |
| **D32** | **NonSpeech7k** | Rashid, Li, & Du (2023), *IET Signal Processing* 17(6):e12233; DOI `10.1049/sil2.12233` | **7,014** clips, 6,289 train and 725 test, 32 kHz mono | 7 classes: breath, cough, cry, laugh, scream, sneeze, yawn | [Zenodo description](https://zenodo.org/records/6967442) specifies **CC-BY-NC-SA-4.0** for noncommercial academic research. Check source recordings separately | No arXiv ID; cleanly separated from `SynParaSpeech` (`2509.14946`) |
| **D33** | **VocalSound** | `arXiv:2205.03433` (ICASSP 2022) | **21,024** crowdsourced clips (3,365 subjects); human non-speech; 44.1 kHz | 6 classes (laughter, sigh, cough, throat clearing, sneeze, sniff) + demographics | [VocalSound](https://github.com/YuanGongND/vocalsound) **CC-BY-SA-4.0** | Classes and terms differ from NonSpeech7k. Check labels and provenance before combining |
| **D34** | **IEMOCAP** | Busso et al., *LRE* 2008 (USC SAIL) | **~12 h** (10,039 utts / 5,531 4-class); EN | Acted dyadic AV + mocap emotion classification & continuous valence/arousal | **Gated academic DTA (non-commercial)** | Small acted dataset; insufficient as sole commercial SER benchmark |
| **D35** | **MSP-Podcast** | Busso et al., *IEEE TAC* (UTD) | **v2.0 ~409 h** (6,000+ speakers); EN | Natural podcast categorical emotions & continuous arousal/valence/dominance | **Gated academic DTA (non-commercial)** | Largest natural SER dataset; requires dedicated commercial license |
| **D36** | **MELD** | `arXiv:1810.02508` (ACL 2019) | **~13,700 utts** (1,433 sitcom dialogues); EN | Multi-party sitcom audio-video-text multimodal SER | **GPL-3.0 (strong copyleft)** | **Unpacked to prevent license conflation**: copyrighted TV clips + GPL-3.0 scripts |
| **D37** | **RAVDESS** | Livingstone & Russo, *PLoS ONE* 2018 | **7,356** AV files (24 actors); EN; 48 kHz | 8 acted speech & song emotions at normal and strong intensity | **CC-BY-NC-SA-4.0 (non-commercial)** | Fixed-sentence studio acting lacks natural context; non-commercial ShareAlike |
| **D38** | **ESD** | Zhou et al., ICASSP 2021 | **>29 h** (35,000 utts, 20 speakers); EN, ZH | 5 parallel emotions tailored to emotional voice conversion & synthesis | **Academic / teaching request (non-commercial)** | Strong EN/ZH parallel alignment; no commercial redistribution rights |
| **D39** | **EmoBox** | `arXiv:2406.07162`; GH `emo-box/EmoBox` | Unifies **32 SER corpora**; **14 languages** | Multilingual unified SER evaluation splits and benchmarking harness | Harness **MIT**; **each of 32 underlying datasets keeps its own license** | Code is permissive, but commercial training must filter out NC/DTA subsets |

### 1A.3 Spoken Dialogue, Full-Duplex & Voice-Assistant Alignment Corpora (16 Corpora)

| ID | Corpus Name | Verified Citation / URL | Scale (Hours / Clips / Langs & SR) | Domain & Annotations | Exact License & Commercial Boundary | Pitfalls, Contamination & Drift Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **D40** | **DuplexChat** | `arXiv:2607.04941` (Univ. Tokyo / AIST) | **415,357 h** (282,634 h EN + 132,723 h JA) | Speaker-separated dual-track podcast timestamp manifests for full-duplex pre-training | **Timestamp manifest MIT (no audio redistributed; verify per-podcast rights)** | 200x Fisher scale; metadata pointers only + minor residual bleed |
| **D41** | **Seamless Interaction** | `arXiv:2506.22554` (Meta AI) | **>4,000 h** (4,000+ participants); EN | Studio face-to-face HD AV dyadic dialogue w/ head/gaze/facial/gesture & turns | **Meta Research License (non-commercial / gated)** | Gold-standard multimodal social interaction & avatar corpus (Chapters 11, 18) |
| **D42** | **WildTurn** | `arXiv:2608.28630` | **~2,981 h** real-world stereo dialogues; EN | Multi-turn face-to-face & phone conversations w/ reactive/proactive turns & BCs | Open research (verify HF/code release license) | Bridges studio Fisher/CANDOR to in-the-wild proactive turn-taking |
| **D43** | **Fisher English** | Cieri et al., LREC 2004 ([LDC2004S13](https://catalog.ldc.upenn.edu/LDC2004S13) + [LDC2005S13](https://catalog.ldc.upenn.edu/LDC2005S13)) | **~1,960 h** (~11,699 dual-ch calls); EN; **8 kHz** | Spontaneous dual-track telephone calls; core pre-training corpus for Moshi & dGSLM | **Paid LDC Member License (restricted)** | 8 kHz narrowband telephony; check LDC terms before redistributing derived weights |
| **D44** | **Switchboard-1** | Godfrey et al., ICASSP 1992 (`LDC97S62`) | **~260 h** (~2,400 dual-ch calls); EN; **8 kHz** | Spontaneous phone calls w/ rich disfluency, backchannel & turn-boundary markup | **Paid LDC Member License (restricted)** | Classic turn-taking/VAP benchmark; 1990s narrowband telephone channel |
| **D45** | **CANDOR Corpus** | Reece et al., *Science Advances* 2023 (BetterUp) | **~850 h** (1,656 video conversations), EN | Unscripted webcam dyadic AV conversations + psychometric/affective surveys | **Gated research application (BetterUp — NC)** | Real-human pause-handling test source in `Full-Duplex-Bench v1` (`pause_tor_candor`) |
| **D46** | **MultiDialog** | `arXiv:2406.07867`; HF `IVLLab/MultiDialog` | **~340 h** (8,733 audiovisual dialogues in Table 2); EN | Studio face-to-face multi-turn spoken AV dialogue w/ turn-level emotions | **CC-BY-NC-4.0 (non-commercial)** | High-value academic AV dialogue SFT set complementing Seamless Interaction |
| **D47** | **SpokenWOZ** | `arXiv:2305.13040` (NeurIPS 2023) | **249 h** (5,700 human-to-human dialogues); EN | Task-oriented spoken Dialogue State Tracking (DST) across 8 enterprise domains | **CC-BY-NC-4.0 (non-commercial)** | Unpacked from `DailyTalk`; flagship enterprise spoken slot-filling benchmark |
| **D48** | **DailyTalk** | `arXiv:2207.01063` | **~20 h** (2,541 studio dyadic dialogues); EN; 44.1 kHz | High-fidelity studio conversational TTS corpus | **CC-BY-SA-4.0 (ShareAlike)** | Unpacked from `SpokenWOZ` to separate SA from NC terms |
| **D49** | **VoiceAssistant-400K** | `arXiv:2408.16725` (*Mini-Omni*); HF [gpt-omni/VoiceAssistant-400K](https://huggingface.co/datasets/gpt-omni/VoiceAssistant-400K) | **~470k rows** in the HF train split, EN, counted before deduplicating instructions | Spoken-style rewritten text + TTS-rendered assistant SFT corpus | **Apache-2.0 (commercial OK)** | Purely synthetic TTS audio; mix with real human speech to avoid prosody flattening |
| **D50** | **InstructS2S-200K** | `arXiv:2409.06666` (*LLaMA-Omni*) | **200,000** instruction pairs; EN | Spoken-style instruction and TTS-synthesized response pairs for S2S assistants | Open research (verify HF & TTS synthesis terms) | Narrow synthetic distribution; suited mainly for early S2S cold-start alignment |
| **D51** | **UltraVoice** | `arXiv:2510.22588`; GH `bigai-nlco/UltraVoice` | **>830 h** (100,770 spoken dialogues); EN, ZH multilingual | Style-controlled spoken dialogue SFT across emotion, speed, volume, accent, lang | **MIT (commercial OK)** | Rare permissive large-scale style-controllable S2S dialogue SFT corpus |
| **D52** | **StyleTalk** | `arXiv:2402.12786` | Style-paired spoken dialogue set; EN | Identical text rendered across contrasting styles to test paralinguistic response | Open research (verify release card) | Compact set best used as auxiliary paralinguistic evaluation |
| **D53** | **PodcastFillers** | `arXiv:2203.15135` | **~35,000** fillers and **50,000** other sound annotations, EN | Real podcast filler words (uh/um), laughter, and breath timestamps | Open research / CC (verify podcast source audio) | Ideal for training realistic filler and hesitation boundary detectors |
| **D54** | **Magic Data Full-Duplex** | `arXiv:2509.04093` | **~15 h** acoustically isolated dual-track; ZH, EN | Real human overlap, laughter, backchannels, and barge-ins on isolated channels | Open research (verify release terms) | Small scale but cleanly isolated for full-duplex fine-tuning and diagnostics |
| **D55** | **Audio-Alpaca** | `arXiv:2404.09956` (*Tango 2*); HF | **~15,000** chosen/rejected preference triplets; EN general audio | Direct Preference Optimization (DPO) alignment for text-to-audio diffusion/flow | Open research (verify AudioCaps/WavCaps sources) | Canonical early audio DPO corpus; relies on synthetic negative perturbations |

### 1A.4 General Audio Events, Captioning, Music & Audio-Visual Corpora (24 Corpora)

| ID | Corpus Name | Verified Citation / URL | Scale & Modality | Domain & Annotations | Exact License & Commercial Boundary | Pitfalls, Contamination & Drift Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **D56** | **AudioSet** | Gemmeke et al., ICASSP 2017 | **~2.08M** 10 s clips (~5,800 h); 632 ontology classes | Weakly labeled general audio event tagging & SSL (`Audio-MAE`, `BEATs`) | Metadata **CC-BY-4.0**; **YouTube audio link rot & ToS** | **Severe link rot**: 15%–25%+ clips unavailable by 2026; strong class imbalance |
| **D57** | **FSD50K** | `arXiv:2010.00475` (IEEE TASLP 2021); Zenodo | **51,197** clips (~108.3 h); 200 classes; 44.1 kHz | Human-verified, clip-level weak labels for sound events, with Freesound waveforms and no onset or offset annotations | **Per-clip mixed**: CC0 / CC-BY / **CC-BY-NC** (must filter NC!) | Distinguish clip classification from event localization and check each clip’s license |
| **D58** | **AudioCaps** | Kim et al., [NAACL 2019](https://aclanthology.org/N19-1011/) | **~46k** clips in the original paper, EN captions | Human-written audio captioning & text-to-SFX evaluation | Metadata **MIT / CC-BY**; **YouTube audio dependency** | Unpacked from Clotho; YouTube takedowns cause differing evaluation denominators |
| **D59** | **Clotho v2.1** | `arXiv:1910.09387`; Zenodo | **5,929** clips in public caption tables (3,839 development, 1,045 validation, 1,045 evaluation), 5 captions each, EN | Human audio captioning & T2A evaluation (self-hosted Freesound) | [Zenodo v2.1](https://zenodo.org/records/4783391) requires attribution and noncommercial use of captions. Check each clip’s Freesound license | State the splits used. Count test clips with withheld captions separately |
| **D60** | **WavCaps** | `arXiv:2303.17395` (IEEE TASLP 2024) | **~403,050** audio-caption pairs (~7,568 h); EN | LLM-rewritten captions over Freesound, BBC SFX, SoundBible, AudioSet | **Mixed / NC taint**: **BBC Sound Effects is strictly NC** | Must strip BBC SFX and NC Freesound splits before commercial T2A/Audio-LLM training |
| **D61** | **Auto-ACD** | `arXiv:2309.11500` (ACM MM 2024) | **>1.5M** audio-text pairs in the paper, **>1.9M** on the [dataset card](https://huggingface.co/datasets/Loie/Auto-ACD), EN | Audio-visual fused captions combining visual and acoustic metadata | Open research metadata (YouTube link rot & ToS) | Unpacked from `AudioSetCaps`; off-screen sounds risk visual-to-audio hallucination |
| **D62** | **AudioSetCaps** | `arXiv:2411.18953` | **1.9M** AudioSet pairs (**~6.0M** total w/ VGGSound + YT-8M); EN | Fine-grained CLAP-filtered audio captioning corpus reducing hallucination | Open research metadata (CC-BY / YouTube terms) | Distinguish `1.9M` AudioSet subset vs `6.0M` total; subject to YouTube link rot |
| **D63** | **AudioSkills & AudioSkills-XL** | AF2 `2503.03983` / AF3 `2507.08128` / HF [nvidia/AudioSkills](https://huggingface.co/datasets/nvidia/AudioSkills) | **~10,000,000** QA pairs (+4.5M in `-XL`); EN speech/sound/music | Skill-targeted audio reasoning QA (temporal, counting, attribution, music theory) | **NVIDIA OneWay Noncommercial** (+ synthetic ToS & upstream audio) | **Major NC trap**: text QA only (users fetch audio separately); strictly non-commercial |
| **D64** | **OpenAQA-5M** | `arXiv:2305.10790` (*LTU*) | **1.9M** closed-ended and **3.7M** open-ended audio QA triples, EN | General audio understanding & instruction-tuning corpus | Open research (aggregates mixed public/NC audio) | Distinguish from `OpenAudioBench` and `OpenAudio-S1`; never write vague `OpenAudio` |
| **D65** | **DeSTA-AQA5M** | `arXiv:2507.02768` (*DeSTA2.5-Audio*) | **5,000,000** self-generated QA pairs (~7,000 h audio); EN | Self-generated LLM alignment preventing catastrophic text forgetting during audio SFT | Open research (verify underlying audio subset licenses) | Canonical anti-forgetting audio alignment corpus |
| **D66** | **CoTA (Audio-Reasoner)** | `arXiv:2503.02318` | **1,200,000** structured audio CoT samples; EN | Plan → perceive → reason → summarize multi-step acoustic CoT training | Open research (verify underlying open audio sources) | Cold-start audio CoT set; naive long-text CoT imitation risks inverted scaling |
| **D67** | **TACOS** | `arXiv:2505.07609` | **~12,000** timestamp-aligned clips; EN | Fine-grained temporally grounded audio event onset/offset captions | Open research | Closes the temporal boundary gap left by coarse clip-level captions |
| **D68** | **CompA** | `arXiv:2310.08753` (ICLR 2024) | Compositional contrast audio-text pairs; EN | Event ordering (A before B) and acoustic attribute binding | Open research | Exposed bag-of-words order blindness in early CLAP-style encoders |
| **D69** | **VGGSound** | `arXiv:2004.14368` (ICASSP 2020) | **>210,000** videos in 310 classes in the original paper | Visually visible sound sources for AV correspondence & V2A Foley (`MMAudio`) | Metadata **CC-BY-4.0**; **YouTube video/audio copyright & rot** | Record the retrieval date, available video IDs and class count for replication |
| **D70** | **Slakh2100** | `arXiv:1909.08494` (WASPAA 2019); `slakh.com` | **2,100** multi-track songs (~145 h) + MIDI; 44.1 kHz | Multi-stem music source separation & symbolic MIDI-to-audio synthesis | **CC-BY-4.0 (commercial OK)** | Sample-based virtual timbres lack acoustic bleed and human vocals |
| **D71** | **MTG-Jamendo** | Bogdanov et al., ICML 2019 ML4MD Workshop; Zenodo (**no arXiv**) | **55,701** full tracks (195 tags); 44.1 kHz MP3 | Genre, instrument & mood auto-tagging; rights-trackable music pre-training | **Per-track Creative Commons** (contains substantial **CC-BY-NC / ND**) | Unpacked from FMA and **has NO arXiv ID**; filter NC/ND tracks for commercial use |
| **D72** | **FMA** | `arXiv:1612.01840` (ISMIR 2017); GH `mdeff/fma` | **106,574** tracks, **343 days** of audio, **917 GiB** of storage, 161 genres | Large-scale open raw-waveform MIR and music understanding | **Per-track Creative Commons** (contains substantial **CC-BY-NC / ND**) | Hosts actual audio unlike waveform-free MSD; requires per-track license filtering |
| **D73** | **MusicCaps** | `arXiv:2301.11325` (*MusicLM*) | **5,521** expert music captions (10 s clips); EN | Classic text-to-music (T2M) evaluation set | Captions **CC-BY-SA-4.0**; **YouTube AudioSet audio** | Link rot + ShareAlike; pair with `SongDescriber` and `MuChoMusic` |
| **D74** | **LP-MusicCaps** | `arXiv:2307.16372` (ISMIR 2023) | **~2.2M** pseudo music captions (500k tracks); EN | LLM tag-to-caption expansion for large-scale music-text alignment | Metadata **CC-BY-4.0**; **depends on source track rights** | Pseudo-captions contain occasional music-theory hallucinations |
| **D75** | **MusicBench** | `arXiv:2311.08355` (*Mustango*); HF | **>52,000** music clips; EN theory captions | Explicit chord, meter, key, and tempo music-theory control tags | Open research (verify HF derived audio terms) | Addresses lack of precise chord/BPM control in generic music descriptions |
| **D76** | **SongDescriber (SDD)** | `arXiv:2311.10057` (NeurIPS 2023 Workshop) | **706** tracks / **~1,100** human captions; 44.1 kHz | Rights-clean music captioning & cross-modal retrieval benchmark | Captions **CC-BY-SA-4.0** + CC music tracks | Link-rot-free alternative to MusicCaps for reproducible music understanding eval |
| **D77** | **MUSIC-AVQA** | `arXiv:2203.14072` (CVPR 2022) | **45,867** AV QA pairs (9,288 videos); EN | Spatiotemporal instrument localization, counting, and joint AV QA | **CC-BY-NC-4.0 (non-commercial)** | Unpacked from VALOR; watch visual-only prior shortcuts |
| **D78** | **VALOR** | `arXiv:2304.08345` | **1.18M** pretraining videos (VALOR-1M) and **32k** evaluation videos (VALOR-32K), both with human audiovisual captions, EN | Tri-modal audio-visual-text captioning and retrieval pre-training | Scripts **MIT**; **verify YouTube AV sources** | Separate license profile from `MUSIC-AVQA`; track independently |
| **D79** | **Ego4D** | `arXiv:2110.07058` (CVPR 2022) | **3,670 h** of egocentric video, with audio for a subset | First-person speaker diarization, active speaker detection, AV memory | **Gated non-commercial agreement required** | Premier smart-glasses/embodied benchmark; strictly non-commercial |

### 1A.5 Clinical, Bioacoustics, Multilingual Code-Switching & Embodied Edge Corpora (9 Corpora)

| ID | Corpus Name | Verified Citation / URL | Scale & Domain | Domain & Annotations | Exact License & Commercial Boundary | Pitfalls, Contamination & Drift Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **D80** | **Speech Accessibility Project (SAP)** | `arXiv:2507.22047` (SAP-240430, UIUC; 1st author X. Zheng) | **~415 h**, **524** participants; EN dysarthric speech | **5 etiologies**: Parkinson's (~73.4%), Down Syndrome, ALS, Cerebral Palsy, Stroke | **Strict UIUC / industry ethics DUA** (no redistribution or biometric misuse) | Gold-standard clinical/accessibility ASR corpus; enforce ethics governance |
| **D81** | **Bridge2AI-Voice v2.0** | NIH Bridge2AI-Voice; MARVEL eval in `2508.20717` | Derived features from 19,271 recordings of 442 participants in [v2.0.0](https://physionet.org/content/b2ai-voice/2.0.0/) | Neurological (Parkinson's), mood (depression), laryngeal & respiratory screening | **Strict NIH / PhysioNet clinical ethics DUA** | Check which FDA or EU AI Act requirements apply to the intended use (Chapters 17, 19). Do not use these features for diagnosis without authorization. |
| **D82** | **BirdSet** | `arXiv:2403.10380`; HF `DBD-research-group/BirdSet` | **>6,800 h** train (>520k focal) + **>400 h** eval (8 soundscapes); **~10,000** species | Large-scale bioacoustic classification testing focal → soundscape shift | Data **CC-BY-NC-4.0** (filters out `CC-ND`); code **BSD-3-Clause** | Companion to `BEANS-Next` for Chapter 19 bioacoustic domain-shift evaluation |
| **D83** | **SwitchLingua** | `arXiv:2506.00087` | Large-scale multilingual code-switching speech; multilingual | Intra- and inter-sentential natural code-switching ASR & understanding | Open research (verify release license) | Essential test for dominant-language overwrite during code-switching |
| **D84** | **CS-Dialogue** | `arXiv:2502.18913` | **104 h** spontaneous ZH-EN code-switching dialogues; ZH-EN | Real Mandarin-English conversational transcription & tonal CS analysis | Open research (verify release license) | Captures real conversational CS rather than artificial stitched speech |
| **D85** | **AfriSpeech-Dialog** | `arXiv:2502.03945` | **50 simulated conversations** in African-accented English | Accented ASR and diarization in medical and nonmedical scenarios, plus medical summarization | Open research (verify CC / research terms) | Report simulated scenarios separately from natural clinical conversations |
| **D86** | **AfriSpeech-MultiBench** | `arXiv:2511.14255` | **Over 100 African English accents**, spanning 10+ countries and 7 application domains | Cross-country clinical, finance, and general African accent robustness | Open research (verify release terms) | Closes Western-skewed blind spots in standard ASR leaderboards |
| **D87** | **OmniTalk (SING)** | `arXiv:2504.08907` | Synthetic spatial speech based on LibriSpeech, EN | Single-mic physical microstructure DoA estimation & directional ASR | Open research | Physical single-mic microstructure paradigm (not multi-mic beamforming) |
| **D88** | **LIBERO-Audio** | `arXiv:2610.16313` | **8** contact-acoustic robot manipulation tasks; embodied AV | Waveform-level causal contact acoustics bound to robot arm trajectories | Open research | Benchmarks closed-loop auditory necessity in embodied Audio-VLA policies |

---

## 1B. Master Benchmarks & Challenges Encyclopedia (Strict 1-Entity-Per-Row, `[B-Official Docs & Paper]`)

This section unpacks the full cross-domain evaluation stack into **88 single-entity verified benchmarks** (covering all 62 core frontier benchmark families with zero bundled rows), spanning omni reasoning, long-context audio, full-duplex dialogue, voice-agent tool use, ASR/diarization, TTS, enhancement, safety, and bioacoustics.

### 1B.1 Omni / Speech Understanding, Audio Reasoning, Hallucination & Long-Context Benchmarks (27 Benchmarks)

**B01 scorer diagnostics.** Pin [MMAU evaluation.py](https://github.com/Sakshi113/MMAU/blob/110127f54c0dfba3faa5ec9feee4a7e4148679c5/evaluation.py#L8) alongside the test split. Keep the reported protocol score. Separately record total questions, evaluated questions and correct answers. A missing prediction key skips the item. An empty prediction counts toward the denominator.

| Synthetic two-item case | Coverage | Accuracy on evaluated items |
|---|---|---|
| First correct, second key missing | 1/2 | 1/1 |
| First correct, second empty | 2/2 | 1/2 |

The word-set rule can accept `not rain` for `rain` against `wind`. Reversing `rain thunder` preserves its word set. Flag negation and order for manual review. These examples do not quantify the effect on published results.

Use the original scorer as `correct`. This diagnostic only counts coverage. It leaves every scored judgment intact.

```python
def coverage_diagnostic(item_ids, predictions, correct):
    evaluated = [k for k in item_ids if k in predictions]
    hits = sum(bool(correct(k, predictions[k])) for k in evaluated)
    return {"total": len(item_ids), "evaluated": len(evaluated), "correct": hits,
            "coverage": len(evaluated) / len(item_ids) if item_ids else None,
            "accuracy_scored": hits / len(evaluated) if evaluated else None}
```

| ID | Benchmark Name | Verified Citation / URL | Scale & Languages | Task Taxonomy & Metrics | License | Contamination, Drift & Misuse Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B01** | **MMAU** | `arXiv:2410.19168` (ICLR 2025); GH `Sakshi113/MMAU` | **10,000** clips / 27 skills (`test-mini`: **1,000**); EN speech/sound/music | Expert acoustic perception & multi-step reasoning; MCQ Accuracy (%) | Code **Apache-2.0**; mixed audio | **Critical version drift**: `v05.15.25` revised ~25% QAs, shifting identical weights by **+5–6 pp**; always tag split version |
| **B02** | **MMAU-Pro** | `arXiv:2508.13992` | **5,305** audio-QA pairs / **49** skills; multilingual/spatial/long audio | Spatial, long-form, multi-audio, open-ended & multilingual reasoning; Acc / LLM-judge | Open research | Report multiple-choice and open-ended results separately and break out spatial reasoning |
| **B03** | **MMAR** | `arXiv:2505.13032`; GH `ddlBoJack/MMAR` | **1,000** curated real-world audio QAs; EN / multilingual scenes | 4-layer reasoning hierarchy (Signal → Perception → Semantic → Cultural); Acc (%) | **Apache-2.0** | Strong ceiling resistance (Gemini 3.1 Pro 83.7%, Qwen3.5-Omni-Plus 80.0%, open 66.4%) |
| **B04** | **MMSU** | `arXiv:2506.04779`; GH `dingdongwang/MMSU` | **5,000** triplets / **47** tasks; EN natural speech | Linguistic-theory grounded: phonetics, prosody, rhetoric, syntax, semantics; Acc (%) | Open research | Targets linguistic and paralinguistic depth missed by general sound-event benchmarks |
| **B05** | **SAKURA** | `arXiv:2505.13237` (Interspeech 2025, NTU); GH `ckyang1124/SAKURA` | 4-track multi-hop attribute QA (Gender/Language/Emotion/Animal); multilingual | Separates **single-hop perception** from **multi-hop world-knowledge reasoning**; Acc (%) | Open research (verify GH license) | Proved LALMs perceive attributes in single-hop yet drop them during multi-hop reasoning |
| **B06** | **HalluAudio** | `arXiv:2604.19300`; GH `Feiyuzhao25/halluaudio` | **5,720** verified QAs (2,200 speech / 1,958 sound / 1,562 music); EN | Report accuracy, yes-answer ratio and false refusal rate by audio domain | Open research | Separate wrong answers, unsupported claims and excessive refusals |
| **B07** | **VoiceGiraffe** | `arXiv:2605.27976` (Alibaba et al., May 2026) | **1,500** QAs / **123** unedited recordings (**113.1 h**, avg **55.2 min**, 34% >1 h); **EN & ZH** | **Extreme Long-Context Audio-Language Understanding** (podcasts/sports/dramas/news); Acc | Open research | **Core errata fix**: hour-scale unedited audio QA, **NOT multi-turn dialogue memory** |
| **B08** | **BLAB** | `arXiv:2505.03054` | Long conversations over 15 min and up to 2 h, EN | Localization, duration estimates, emotion and counting with task-specific scores | Open research | Separate complete conversations from short clips embedded in noise |
| **B09** | **AudioMarathon** | `arXiv:2510.07293` | Speech, sound and music lasting 90–300 s | Content extraction, classification and speaker modeling. Report F1 and ASR word accuracy | Open research | Report latency and peak GPU memory separately. For hour-long audio see BLAB and VoiceGiraffe |
| **B10** | **Audio MultiChallenge** | `arXiv:2512.14865` (Scale AI); GH `ScaleAI/audiomc` | **452** natural multi-turn spoken dialogues (47 humans), **1,712** rubrics; EN | **Multi-turn spoken dialogue memory** (4 axes): Memory, Instruction, Coherence, Voice Editing | Open-source (Scale AI GH) | Canonical multi-turn spoken dialogue memory benchmark (`Step-Audio-R1.5` 41.15%, `StepAudio 3` 49.3%) |
| **B11** | **ParaPairAudioBench** | `arXiv:2606.24648` (Jeon et al., NAVER Cloud) | **5,175** audio pairs; EN | Pairwise paralinguistic evaluation for **LALM-as-a-Judge** (Style/Rate/Emphasis/Age/Gender) | Open research | Exposes acoustic judge miscalibration & position bias; exact ID ends in `24648` |
| **B12** | **LALM-as-a-Judge** | `arXiv:2602.04796` | **24,000** multi-turn spoken dialogues; EN | Social safety, toxicity & policy-adherence judge agreement and bias auditing | Open research | Unpacked from AudioJudge; anchors Chapter 14 Redline 2 judge calibration analysis |
| **B13** | **AudioJudge** | `arXiv:2507.12705` | Multi-aspect speech judge benchmark suite; EN | Pronunciation, speaking rate, speaker ID, and quality preference judge agreement & bias | Open research | Paired with `ParaPairAudioBench` to mandate position-swapped audio judge protocols |
| **B14** | **AIR-Bench** | `arXiv:2402.07729` (ACL 2024); GH `OFA-Sys/AIR-Bench` | Foundation 19 tasks (~19k MCQs) + Chat 2k open Qs; EN speech/sound/music | Early unified audio-LLM comprehension & open chat; Acc (%) + GPT-4 judge (1–10) | Code **Apache-2.0**; data **CC-BY-NC-SA-4.0** | Text-only GPT-4 judge ignores acoustic output fidelity; retain mainly as historical baseline |
| **B15** | **AudioBench** | `arXiv:2406.16020`; GH `AudioLLMs/AudioBench` | **8** task categories across **26** public datasets; EN / multilingual | Unified harness for speech, sound scenes, paralinguistics & instruction following | Harness **Apache-2.0**; mixed upstream data | Standard evaluation harness; audit per-subset licenses before commercial training |
| **B16** | **VoiceBench** | `arXiv:2410.17196`; GH `MatthewCYM/VoiceBench` | Choose subsets from the [repository](https://github.com/MatthewCYM/VoiceBench). Its English `mmsu` has 3,074 synthesized queries | Spoken assistant instruction following, knowledge QA, robustness & safety; 0–100 score | Code **Apache-2.0** | This subset adapts MMLU-Pro. Report it separately from the 5,000 examples in B04 |
| **B17** | **OpenAudioBench** | HF `baichuan-inc/OpenAudioBench` | **2,701** samples (5 subsets: Reasoning/LlamaQ/WebQ/TriviaQA/AlpacaEval); EN | Speech QA, logical reasoning & open instruction QA; Acc / GPT-4 judge | **Apache-2.0** | Heavily TTS-derived from text QA datasets; watch text pre-training contamination |
| **B18** | **Big-Bench Audio** | Artificial Analysis (2025); HF `ArtificialAnalysis/big_bench_audio` | **1,000** TTS-synthesized questions (4 BBH categories); EN | S2T & S2S multi-step logical reasoning quantifying the "voice tax" vs text BBH | Open eval dataset (HF) | Synthetic TTS over BBH text; rapidly saturating on S2T (`Step-Audio-R1` 98.7%) |
| **B19** | **SD-Eval** | `arXiv:2406.13340` (NeurIPS 2024); GH `amphionspace/SD-Eval` | **7,303** utterances / **8.76 h** (8 upstream datasets); EN | Spoken dialogue *beyond words*: Emotion, Accent, Age, Background Sound; text metrics, LLM judges and human ratings | Wrapper **Apache-2.0**; mixed upstream audio | Single-turn; test on minimal acoustic-contrast pairs to block text shortcuts |
| **B20** | **URO-Bench** | `arXiv:2502.17810` (ACL 2025); GH `Ruiqi-Yan/URO-Bench` | `Basic`/`Pro` tracks x 20 = **40 datasets** (mini 1k); EN, ZH multilingual | Understanding (U), Reasoning (R), Oral multi-round conversation (O); multi-metric | Harness **MIT**; mixed 40-set licenses | Report Basic and Pro tracks separately so macro averages do not hide failure modes |
| **B21** | **WildSpeech-Bench** | `arXiv:2506.21875` (Tencent) | **1,100** English queries with synthetic and human speech plus noise augmentation | 5 intent axes incl. **Paralinguistic-Featured** (pauses, stress, tone, stuttering, homophones) | **CC-BY-4.0** | Use query-specific checklists and report the 100 paralinguistic queries separately |
| **B22** | **VoxEval** | `arXiv:2501.04962` (ACL 2025) | **13,938** SpeechQA pairs (MMLU + spoken math); EN diverse accents/timbres | Pure audio-in/audio-out S2S knowledge, acoustic robustness, spoken math; S2S Acc (%) | **CC-BY-4.0** | Measures spoken-math voice tax; control for underlying MMLU text memorization |
| **B23** | **S2S-Arena** | `arXiv:2503.05085` | **1,243** spoken queries across four interaction levels | Compare two anonymous spoken responses for semantic and paralinguistic instruction following. Update Elo by wins and losses | Academic research | Report human preferences, automatic judgments and their agreement separately |
| **B24** | **IFEval-Audio** | `arXiv:2505.16774` | **280** structured constraint triples; EN | Audio with written instructions. Check output format and other constraints by rule. Pass rate (%) | **Apache-2.0** | Pairs with `Speech-IFEval` to replace nonexistent informal benchmark names |
| **B25** | **Speech-IFEval** | `arXiv:2505.19037` | Speech tasks with written output constraints; EN | **Forgetting rate** compares instruction-following rates against a cascade using the original text model, as a relative difference | Open research | Standard diagnostic in Chapter 10 for anti-forgetting multimodal alignment |
| **B26** | **Dynamic-SUPERB v1** | `arXiv:2309.09510` (ICASSP 2024) | 55 evaluation instances from 33 tasks and 22 datasets, multilingual | Foundational dynamic collaborative speech instruction benchmark; per-task Acc | **No root LICENSE (`L14`)** | Exact verified ID is `2309.09510`; active benchmarking moved to Phase-2 |
| **B27** | **Dynamic-SUPERB Phase-2** | `arXiv:2411.05361` (ICLR 2025); GH `dynamic-superb/dynamic-superb` | **180** speech, music and environmental audio tasks including classification, regression and sequence generation; multilingual | Broad open-task generalization across universal audio-language models | **No root LICENSE (mixed sources, `L14`)** | Keep strictly inside internal academic benchmarking; never package commercially |

### 1B.2 Tri-Modal Audio-Visual Omni Benchmarks (7 Benchmarks)

| ID | Benchmark Name | Verified Citation / URL | Scale & Languages | Task Taxonomy & Metrics | License | Contamination, Drift & Misuse Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B28** | **OmniBench** | `arXiv:2409.15272` | **1,142** tri-modal QA pairs; EN | Strict tri-modal (image + audio + text) joint reasoning; MCQ Accuracy (%) | Open research | GPT-4o 57.62% uses an image and an audio transcript ([Table 4](https://arxiv.org/html/2409.15272v6)). See Table 3 for audio input. |
| **B29** | **WorldSense** | `arXiv:2502.04326` | **3,172** QAs / **1,662** videos; EN AV | Real-world omni-modal video+audio understanding (8 domains / 26 tasks); MCQ Acc | Open research (YouTube videos) | Strong headroom (`Gemini 3.1 Pro` 65.5%, `Qwen3.5-Omni-Plus` 62.8%); YouTube link rot |
| **B30** | **Daily-Omni** | `arXiv:2505.17862` | **1,197** daily-life AV QAs; EN AV | Audio-visual temporal alignment & daily event reasoning (25% chance); MCQ Acc | Open research (YouTube) | Rapid 2026 climb: `WITA-Omni 1.0` 86.22%, `Qwen3.8-Omni-Flash` 85.10%, `MiniCPM-o 4.5` 80.2% |
| **B31** | **AV-Odyssey Bench** | `arXiv:2412.02611` | **4,555** human-annotated MCQs; EN AV | **26 tasks / 10 domains** coupling pitch, loudness, timbre, melody & duration w/ video | Open research | Explicitly engineered to block visual-only answer shortcuts |
| **B32** | **OmniVideoBench** | `arXiv:2510.10689`; GH `NJU-LINK/OmniVideoBench` | **1,000** QAs / **628** videos (up to **30 min**) w/ CoT traces; EN AV | **13 question types** testing modality complementarity & long-AV logical consistency | Open research | 30-min videos expose coarse frame-sampling and audio-chunk desynchronization |
| **B33** | **Video-MME** | `arXiv:2405.21075` | **2,700** Qs (Short / Medium / Long); EN AV | Comprehensive multi-duration video & audio-visual understanding; Accuracy (%) | Open research (YouTube) | **Strict mode rule**: never mix **`w/ sub`** (available subtitles), **`w/ audio`**, and **`w/o sub`** |
| **B34** | **OVO-Bench** | `arXiv:2501.05510` | 644 videos and 2,814 QA pairs | Online video understanding across backward tracing, real-time perception and forward active responding | Open research (YouTube) | Restrict visible frames by query time. State whether the model receives audio |

### 1B.3 Full-Duplex Dialogue, Turn-Taking & Voice Agent Tool-Use Benchmarks (15 Benchmarks)

| ID | Benchmark Name | Verified Citation / URL | Scale & Languages | Task Taxonomy & Metrics | License | Contamination, Drift & Misuse Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B35** | **Full-Duplex-Bench v1** | `arXiv:2503.04721`; GH `DanielLin94144/Full-Duplex-Bench` | 4 core turn-taking tracks (synth + CANDOR); EN | Pause Handling, Backchanneling, Smooth Turn-Taking, Interruption; **TOR**, Latency, Quality | **CC-BY-NC-4.0** | Static single-turn clips (`PersonaPlex` 0.070 s smooth; `VoiceChat` 0.153 pause TOR) |
| **B36** | **Full-Duplex-Bench v1.5** | `arXiv:2507.23159`; GH `DanielLin94144/Full-Duplex-Bench` | Extended multi-dimension duplex suite; EN | Backchannel resumption/through-rate, stopping latency, overlap handling | **CC-BY-NC-4.0** | Standard v1 companion (`VoiceChat` 93.0% BC resumption; used by `Self-Listening` & `AdaptDuplex`) |
| **B37** | **Full-Duplex-Bench v2** | `arXiv:2510.07838` (ACL 2026) | Streaming multi-turn automated examiner; EN | **4 interactive task families** (Daily, Correction, Entity Tracking, Safety) under Fast/Slow pacing | **CC-BY-NC-4.0** | Closes v1 static-clip limitation via automated multi-turn streaming examination |
| **B38** | **Full-Duplex-Bench v3** | `arXiv:2604.04847`; GH `DanielLin94144/Full-Duplex-Bench` | Real human disfluent multi-step tool tasks; EN | Full-duplex multi-step **tool use under disfluency** & interruptions; **Pass@1**, Arg Acc, Latency | **CC-BY-NC-4.0** | Exposes cascade bottleneck: `GPT-Realtime` 0.600 @ 6.89 s vs cascade 0.450 @ 10.12 s / 33% interrupt |
| **B39** | **HumDial-FDBench** | `arXiv:2604.21406` | Human-recorded bilingual duplex challenge; **ZH & EN** | Real human acoustic overlaps, laughter, backchannels & barge-ins (zero TTS stitching) | Open challenge terms | `AdaptDuplex` reaches `69.6–72.9` Final score; removes FDB v1 synthetic-audio gap |
| **B40** | **DuplexSLA-Bench** | `arXiv:2605.20755` | **2,100** cases (1,200 turn-taking + 900 live tool calls); EN / ZH | Concurrent speech + single/multi-action & backchannel-triggered tool execution | Open research | Benchmarks non-blocking live tools (`DuplexSLA` 85.56% @ 0.64 s vs cascade 91.33% @ 2.77 s) |
| **B41** | **AnchorSpeech** | `arXiv:2609.05592` | Ordered-sequence barge-in splits; EN | Post-interruption exact playback-boundary memory ("what did the user actually hear?") | Open research | Exposes phantom-context blindness (`Self-Listening` lifts accuracy from **7.8% to 73.0%**) |
| **B42** | **TickTock-Bench** | `arXiv:2611.06982` | **8** chunk-interleaved duplex tasks; EN | Chunk-level speedup, decoding delay (ms), and max real-time lag under silence pre-drafting | Open research | Validates `Speculative Listening` (2.6–2.8x speak speedup, 23.4x tool speedup, -73% delay) |
| **B43** | **VoiceAgentBench** | `arXiv:2510.07978` (Krutrim AI Labs) | **>6,000** spoken queries; **EN + 6 Indic langs** | Single/multi-turn Tool Selection (TS), Structure (TCS), **Parameter Filling (PF %)** & refusal | Open research | Qwen2.5-Omni 7B scores 99.75% TS and 1.25% PF on single-tool calls. Mean PF across three tasks is 0.51%. |
| **B44** | **$\tau$-Voice / $\tau^3$-Voice** | `arXiv:2603.13686` (Sierra AI / Princeton; lineage `2406.12045`/`2506.07982`); `taubench.com` | 278 tasks across retail, airline and telecom in the original paper | Measure single-attempt task success with `pass@1` and report voice interaction quality separately | Code **MIT** | Distinguish the paper’s $\tau$-Voice from the $\tau^3$-Voice leaderboard. Check tasks and languages for each version |
| **B45** | **Audio2Tool** | `arXiv:2604.22821` (Interspeech); HF `RVtech/Audio2Tool` | **~30,000** spoken tool queries (8 complexity tiers); EN edge domains | Audio-native function calling across Smart Car, Smart Home & Wearables w/ noise/overlap | **CC-BY-4.0** | Edge/IoT counterpart to enterprise `τ-Voice`; uses synthetic cloned reference voices |
| **B46** | **Real-Time Audio Tool Bench** | Mao et al., [withdrawn OpenReview submission](https://openreview.net/forum?id=Ik1wWn6iIr) | **1,040** live streaming tasks (**7 domains, 44 tools**); EN | Check tool choice, arguments and timing for explicit requests, implicit intent and interruptions | Check source terms | Use the withdrawn submission for study design only. Exclude its scores from API rankings |
| **B47** | **Talking Turns** | `arXiv:2503.01174` | Prosodic turn-taking dynamics suite; EN | Fluent turn succession, overlaps, awkward silences & backchanneling; supervised fluency judge | Open research | Complementary turn-timing prosodic diagnostic for Chapter 11 |
| **B48** | **Talk Arena (*Mind the Gap!*)** | `arXiv:2502.15919` (ACL 2025, first author M. Li) | 6 speech-in, text-out systems | 484 participants, 7,500 interactions and pairwise preferences over written responses | Open academic | See also `CAVA`. The experiment did not assess synthesized speech quality. |
| **B49** | **CAVA** | [Official repository](https://github.com/SALT-NLP/CAVA) | Six-axis voice assistant evaluation suite; EN | Turn-taking, instruction following, function calling, tone awareness, safety and latency | Open academic (GH) | Separate non-arXiv companion suite by the same team; never conflate with `2502.15919` |

### 1B.4 ASR, Speaker Diarization & Simultaneous Speech Translation Benchmarks (9 Benchmarks)

| ID | Benchmark Name | Verified Citation / URL | Scale & Languages | Task Taxonomy & Metrics | License | Contamination, Drift & Misuse Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B50** | **HF Open ASR Leaderboard** | `arXiv:2510.06961`; GH `huggingface/open_asr_leaderboard` | **Legacy 8 EN sets** + **2026 `URGENT24` paired clean/noisy**; EN + multilingual | Short-form ASR accuracy (Whisper normalizer), noise robustness & **RTFx** throughput | Harness **Apache-2.0**; mixed 9 sets | `URGENT24` combats benchmaxxing (+7–25 pp noisy WER drop); 2026 leaders: **Cohere Transcribe 2** & **Granite 5.0 TurboCTC** (`2609.20104`) |
| **B51** | **CHiME-6 / 7 / 8 DASR** | `2004.09249` (6) / `2306.13734` (7) / `2407.16447` (8 official overview) | 40 h dinner parties & CHiME-6+DiPCo+Mixer6+NOTSOFAR-1 distant arrays; EN | Unsegmented far-field multi-mic overlapping ASR + diarization; **tcpWER** / **cpWER** / DER | Non-commercial CHiME agreement | Cocktail-party gold standard (`MeetEval`); official CHiME-8 overview is Cornell et al. `2407.16447` |
| **B52** | **AMI Meeting Corpus** | Carletta et al., MLMI 2005 | **100 h** (IHM / SDM / MDM arrays); EN | Multi-speaker meeting ASR, diarization & overlap detection; WER / cpWER / DER | **CC-BY-4.0 (commercial OK)** | Unpacked from AliMeeting to keep commercial license distinct; AMI SDM is in Open ASR |
| **B53** | **AliMeeting** | `arXiv:2110.07393` (ICASSP 2022) | **120 h** (8-channel mic array); ZH | Far-field multi-speaker Mandarin overlapping meeting ASR & diarization; CER for ASR and DER for diarization | **Non-commercial academic** | Unpacked from AMI; do not conflate with AMI's CC-BY-4.0 license |
| **B54** | **VoxConverse** | `arXiv:2007.01216` (Chung et al., Interspeech 2020); GH `joonson/voxconverse` | Table 2 gives 448 videos. Dev has 216 videos and 1,218 min. Test has 232 videos and 2,612 min | In-the-wild AV speaker diarization (applause, laughter, crosstalk); DER / JER | Annotations **CC-BY-4.0**; YouTube rot | Core benchmark for `pyannote` & `Sortformer`; canonical ID is `2007.01216` (not UCSD's paper) |
| **B55** | **DIHARD III** | `arXiv:2012.01477` (`LDC2022S14`) | **~67 h** across **11 hard domains** (clinical, court, child, restaurant, etc.); EN + ZH | Multi-domain hard speaker diarization with **0.0 s forgiveness collar**; DER / JER | **Paid LDC Member License** | Match collar, overlap scoring and speech activity detection conditions before comparing DER |
| **B56** | **FLEURS** | `arXiv:2205.12446` (SLT 2022) | Table 2 reports about 1,400 h of parallel read speech in **102 languages** | Massively multilingual ASR, LID & N-way speech translation; WER / CER / BLEU | **CC-BY-4.0** | Cross-language microphone noise variance limits raw FLEURS for high-fidelity TTS eval |
| **B57** | **FLEURS-R** | `arXiv:2408.06227` | Miipher-restored 102-language FLEURS parallel speech; **102 languages** | Multilingual high-fidelity TTS & neural codec reconstruction; UTMOS / PESQ / WER | **CC-BY-4.0** | Unpacked from FLEURS; fixes microphone noise and replaces nonexistent shorthand names |
| **B58** | **RealSI** | `arXiv:2507.17527` (*Seed-LiveInterpret 2.0*) | Long-form multi-speaker ZH↔EN SI evaluation; **ZH ↔ EN** | Simultaneous S2ST under real disfluencies w/ speaker voice cloning; **FLAL**, BLEURT, human Acc | Closed/research (ByteDance Seed) | Benchmarks realistic long-form simultaneous interpretation vs segmented CVSS |

### 1B.5 TTS, Aesthetics & Speech Quality Assessment Benchmarks (7 Benchmarks)

| ID | Benchmark Name | Verified Citation / URL | Scale & Languages | Task Taxonomy & Metrics | License | Contamination, Drift & Misuse Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B59** | **SEED-TTS-Eval** | `arXiv:2406.02430`; GH `BytedanceSpeech/seed-tts-eval` | The original objective test includes 1,000 English and 2,000 Mandarin samples, plus a separate 400-sentence challenge set | Zero-shot voice cloning intelligibility & similarity; WER (Whisper-v3), CER, **SIM-o** | Scripts **MIT**; verify source audio | Check counts for the downloaded split. Hard cases cover repetition and tongue twisters |
| **B60** | **EmergentTTS-Eval** | `arXiv:2505.23009` | **1,645** challenging prompts across 6 categories; EN | Emotions, Paralinguistics, Questions, Syntactic Complexity, Foreign Words, Complex Pron.; Win-Rate | Open research (HF) | Exposes prosody failures hidden by clean WER (`GPT-4o-audio` 65.17% vs `ElevenLabs v2` 35.53%) |
| **B61** | **TTSDS & TTSDS2** | v1 `2407.12707`; v2 `2506.19441`; GH `ttsds/ttsds` | Validated w/ **200 human raters / >11,000 ratings**; multilingual | 5-factor distributional TTS quality (SSL, Intelligibility, Prosody, Speaker, Env.); $\rho=0.67$ | **MIT** | Counters MOS saturation & single-metric gaming via real-vs-synthetic distributional distances |
| **B62** | **CV3-Eval** | `arXiv:2505.17589` (*CosyVoice 3*); GH `FunAudioLLM/CosyVoice` | Objective + subjective in-the-wild splits; **9+ langs + Chinese dialects/accents** | In-the-wild zero-shot, cross-lingual, emotion/accent cloning & expressive continuation | Scripts **Apache-2.0**; mixed clips | Remedies EN/ZH-only clean studio bias of `SEED-TTS-Eval` |
| **B63** | **InstructTTSEval** | `arXiv:2506.16381`; HF | **6,000** test cases (3 tiers x 1k EN + 1k ZH); EN, ZH | 3-tier natural-language TTS control: Acoustic Specs, Style Directives, Role-Play | Open research (HF) | Canonical prompt-controlled TTS benchmark; monitor Audio-LLM judge calibration |
| **B64** | **Meta Audiobox-Aesthetics** | `arXiv:2502.05139`; GH `facebookresearch/audiobox-aesthetics` | Unified aesthetic model across speech, music & SFX; universal audio | 4-axis non-intrusive scoring (1–10): **CE**, **CU**, **PC**, **PQ** | **CC-BY-4.0 (commercial OK)** | Universal perceptual metric; pair w/ `UTMOSv2` (`2409.09305`), `SCOREQ` (`2410.06675`), `NISQA` (`2104.09494`) |
| **B65** | **TTS-Arena-V2 & Speech Arena** | GH `TTS-AGI/TTS-Arena-V2` + Artificial Analysis Speech Arena | Continuous crowdsourced blind A/B preference votes; multilingual | Blind human perceptual preference ranking of commercial & open TTS; Bradley-Terry / Elo | Platform **Apache-2.0** | Gold subjective proxy, yet sensitive to short-utterance bias and prompt selection skew |

### 1B.6 Music Reasoning & Speech Enhancement / Separation Benchmarks (5 Benchmarks)

| ID | Benchmark Name | Verified Citation / URL | Scale & Languages | Task Taxonomy & Metrics | License | Contamination, Drift & Misuse Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B66** | **MuChoMusic** | `arXiv:2408.01337` (ISMIR 2024); GH `mulab-mir/muchomusic` | **1,187** human-validated MCQs / **644** tracks; EN music | Fine-grained music reasoning (harmony, instrumentation, mood, culture/history); MCQ Acc | Code **MIT**; labels **CC-BY-SA-4.0** | Use a text-only control to test reliance on language. Compare separately with `MusicQA` (`2308.11276`) |
| **B67** | **URGENT 2024–2026 Challenge** | `2506.01611` (24) / `2505.23212` (25) / `2601.13531` (**26**) | Multi-corpus, **8–48 kHz** variable SR, **7+ distortions**; multilingual | In the 2026 first track, screen seven distortion types with objective metrics, then rank finalists by listener MOS and CMOS | Open Challenge (MIT / CC-BY-4.0) | Modern SE primary reference superseding `VoiceBank+DEMAND`; 2026 objective #1: **`UniPASE`** (`2604.14606`) |
| **B68** | **DNS Challenge (2020–2023)** | `2001.08662` / `2101.01902`; GH `microsoft/DNS-Challenge` | Hundreds of clean hours + about 150 noise classes + RIRs (16/48 kHz); multilingual | Real-time deep noise suppression, headset/speakerphone & personalized DNS; **DNSMOS P.835** (`2110.01763`) | **MIT** code and scripts, **CC-BY-4.0** documentation and other content. Check each data source | Foundational precursor to `URGENT`; heavily focused on additive noise over multi-distortion SE |
| **B69** | **WHAM! / WHAMR!** | `1907.01160` (WHAM!) / `1910.10279` (WHAMR!) | 20,000 training, 5,000 validation and 3,000 test mixtures. Distinguish min and max duration rules, EN | Noisy & reverberant speech separation + enhancement; SI-SDRi (dB), PESQ, STOI | **Noise CC-BY-NC-4.0 + paid LDC WSJ0** | Unpacked from LibriMix; dual commercial barrier (paid LDC + NC noise) |
| **B70** | **LibriMix** | `arXiv:2005.11262`; GH `JorisCos/LibriMix` | English training splits total **270 h** for Libri2Mix and **186 h** for Libri3Mix | Open 2/3-speaker separation & noisy separation; SI-SDRi, PESQ, WER | Scripts **MIT**; clean CC-BY; **noisy inherits WHAM! NC** | **License trap**: enabling noisy WHAM! mixtures silently inherits **CC-BY-NC-4.0** |

### 1B.7 Safety, Deepfake Anti-Spoofing & Voice Privacy Benchmarks (14 Benchmarks)

| ID | Benchmark Name | Verified Citation / URL | Scale & Languages | Task Taxonomy & Metrics | License | Contamination, Drift & Misuse Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B71** | **ASVspoof 5** | Overview `2408.08739`; Post-Challenge `2601.03944` | Crowdsourced MLS (~2,000 spks + 30k aux), **32 attack algorithms**, **53 teams**; EN | Track 1 standalone CM; Track 2 **SASV** (1st adversarial attacks + codecs); minDCF / **a-DCF** / EER | **Non-Commercial Research (no root LICENSE, `L14`)** | Exact count is **32 attacks / 53 teams**; supersedes studio-biased `ASVspoof 2019` |
| **B72** | **PartialSpoof** | `2104.02518` / `2204.05177`; GH `nii-yamagishilab/PartialSpoof` | Utterance + segment-level spliced real/fake speech; EN | Word- and sub-second **partial forgery localization**; segment EER (%), F1, point localization | **CC-BY-4.0** | Essential Chapter 17 partial-tampering benchmark |
| **B73** | **SpoofCeleb** | `arXiv:2409.17285` | **>2.5M utts**, 1,251 speakers, 23 TTS attack systems; EN | In-the-wild natural speech & large-scale cloned voice anti-spoofing; EER / minDCF | **CC-BY-4.0 (gated)** | Unpacked standalone row addressing studio silence shortcuts |
| **B74** | **In-The-Wild** | `arXiv:2203.16263` | The paper reports about 37.9 h of genuine and spoofed recordings from 58 public figures | Cross-distribution real-world audio deepfake generalization; EER (%) | **CC-BY-NC-4.0** | Harsh out-of-domain test where many studio-trained ASVspoof detectors collapse |
| **B75** | **CodecFake+** | `arXiv:2501.08238` | Covers **31 neural audio codecs** for resynthesis & spoofing; EN | Cross-codec forgery detection & source attribution (CoRS); EER / attribution Acc | Academic research | Unpacked row; distinct from CASIA `2405.04880`/`2406.08112` and Wu et al. `2406.07237` |
| **B76** | **DFADD** | `arXiv:2409.08731` | Diffusion- and flow-matching TTS deepfake speech corpus; EN | Targets detection blind spots on continuous diffusion & OT-CFM synthesizers; EER | Academic research | Closes detection gaps left by legacy AR/GAN vocoder spoofing datasets |
| **B77** | **MLAAD** | `arXiv:2401.09512` | Paper v12 reports 82 languages, 242 TTS models and 1,565.7 h of synthetic speech | Multilingual cross-architecture deepfake generalization & attribution; EER | **CC-BY-NC-4.0** | Remedies English-only evaluation bias in anti-spoofing literature |
| **B78** | **AudioTrust** | `arXiv:2505.16211` (NeurIPS 2025); GH `JusperLee/AudioTrust` | **>4,420** samples, **26 sub-tasks** / 18 setups; EN (+ accents/noise) | **6 trustworthiness pillars**: Fairness, Hallucination, Safety, Privacy, Robustness, Authentication | Code **Apache-2.0**; mixed audio incl. Freesound NC | Broadest non-semantic acoustic trustworthiness suite for audio LLMs |
| **B79** | **AudioSafetyBench / AudioGuard** | `arXiv:2604.08867` | Multi-category harmful audio & acoustic jailbreak suite; EN / multilingual | Acoustic safety refusal rate, over-refusal, and guardrail robustness | Open research | Canonical anchor of the verified audio safety benchmark family |
| **B80** | **SACRED-Bench** | `arXiv:2511.10222` | Cross-modal acoustic safety & red-teaming suite; EN | Assess safety under speech and sound combinations and multispeaker dialogue. Report attack success rate | Open research | Unpacked standalone row targeting spoken dialogue red-teaming |
| **B81** | **JALMBench** | `arXiv:2505.17568` | Large audio-language model jailbreak benchmark; EN | Jailbreak vulnerability across acoustic transforms (rate, pitch, noise, accent); ASR / refusal | Open research | Demonstrates text safety alignment bypass under acoustic perturbations |
| **B82** | **AJailBench** | `arXiv:2505.15406` | 1,495 audio prompts across 10 risk categories in the base set | Report attack success separately on the base set and its perturbed extension | Open research | Complements `JALMBench` with waveform-level adversarial optimization |
| **B83** | **Omni-SafetyBench** | `arXiv:2508.07173` | 972 seed samples and 24 modality configurations yield 23,328 cases | Evaluate conditional safety and consistency across modalities | Open research | Exposes blind spots of single-modality safety filters under joint-modality attacks |
| **B84** | **VoicePrivacy Challenge** | Original initiative `2005.01387`, third challenge (2024) report `2601.11846` | Multi-attacker voice anonymization (LibriSpeech/VCTK/IEMOCAP); EN | Speaker privacy **EER ↑**, linguistic content **WER ↓** and emotion preservation **UAR ↑** | Open Challenge (gated IEMOCAP) | Canonical Chapter 17 §17.4 voice privacy-utility Pareto benchmark |

### 1B.8 Clinical, Bioacoustics & Industrial Edge Benchmarks (4 Benchmarks)

| ID | Benchmark Name | Verified Citation / URL | Scale & Domain | Task Taxonomy & Metrics | License | Contamination, Drift & Misuse Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B85** | **BEANS** | `arXiv:2210.12300` (Earth Species Project) | **12** cross-species classification & detection sets; birds/mammals/marine | Classic fixed-label bioacoustic representation benchmark; Accuracy / mAP | Open scripts + mixed CC data | Unpacked from `BEANS-Next` for historical SSL/Perch comparison |
| **B86** | **BEANS-Next** | `arXiv:2610.10663` (Earth Species Project, Oct 2026) | **45 tasks**, **37,718** examples; birds, mammals, anurans, marine, insects | 4-tier ethological audio-language taxonomy: Perception, Recognition, Scene, In-Context Learning | Open data & code (CC-BY / NC-SA by sub-set) | 2026 leap from fixed classification to full audio-language bioacoustic reasoning (paired w/ `Perch 2.0` `2508.04665` & `NatureLM-audio` `2411.07186`) |
| **B87** | **DCASE 2026 Challenge Task 2** | `arXiv:2606.01578` (1st author **T. Nishida** et al., Jun 2026); Zenodo | **2-channel** (near + far mic) real & toy industrial machines (ToyCar/Fan/Valve) | Noise-aware Unsupervised Anomalous Sound Detection (UASD) under domain shift; AUC / pAUC | Open Challenge / Zenodo CC-BY | **Attribution lock**: lead author on 2024/2025/2026 Task 2 (`2406.07250`/`2506.10097`/`2606.01578`) is **T. Nishida** |
| **B88** | **MARVEL (Bridge2AI-Voice v2.0)** | `arXiv:2508.20717` (NIH Bridge2AI-Voice v2.0) | Nine binary tasks on a subset of Bridge2AI-Voice v2.0 | Report AUROC separately for respiratory, voice and neurological tasks | Check data access terms | MARVEL is the multitask research model. Interpret results within the study sample |

### 1C. Seven Saturated Legacy Baselines (`[Historical / Sanity Baseline Only]`)

The seven legacy corpora and benchmarks below are saturated or structurally obsolete by late 2026. Never cite them as primary SOTA proof; retain them only for sanity checks or historical comparisons:

| # | Saturated / Legacy Baseline | Why Saturated or Obsolete for Primary SOTA Claims | Modern 2025–2026 Replacement(s) |
| :-: | :--- | :--- | :--- |
| **1** | **LibriSpeech `test-clean` (ASR)** | Saturated at `<1.5%` WER (clean read audiobooks); valid only for codec/TTS resynthesis & `LibriSpeech-PC` punct eval | **HF Open ASR (`URGENT24` noisy)**, **CHiME-7/8**, **FLEURS**, **GigaSpeech 2** |
| **2** | **LJSpeech** | Single female speaker, 24 h; suitable only for toy vocoder or flow-matching unit debugging | **LibriTTS-R**, **Emilia-YODAS** (CC-BY-4.0), **CV3-Eval** |
| **3** | **ESC-50** | Only 2,000 clips (>97% supervised, >90% zero-shot CLAP) | **FSD50K**, **MMAU-Pro**, **MMAR**, **AudioSet** |
| **4** | **VoiceBank+DEMAND** | Only **2 test speakers** (824 utts); trivially overfit with single-distortion noise | **URGENT 2024–2026** (`2601.13531`), **DNS Challenge** |
| **5** | **ASVspoof 2019 (LA)** | Studio VCTK bias; detectors overfit silence trimming and collapse on real-world audio | **ASVspoof 5** (`2601.03944`, 32 attacks), **SpoofCeleb**, **In-The-Wild**, **CodecFake+**, **MLAAD** |
| **6** | **Million Song Dataset (MSD)** | Metadata and legacy Echo Nest features only — **zero raw audio waveforms** due to copyright | **MTG-Jamendo**, **FMA**, **SongDescriber**, **MuChoMusic**, **Slakh2100** |
| **7** | **SUPERB v1** (plus clean EN/ZH `SEED-TTS-Eval`) | Frozen SSL probing and clean EN/ZH TTS WER (< human GT 2.14%/1.26%) have hit ceiling | **Dynamic-SUPERB Phase-2**, **MMAU-Pro**, **MMSU**; **CV3-Eval**, **EmergentTTS-Eval**, **TTSDS2**, **InstructTTSEval** |

---

## 2. Closed-Source Technical Reports, System Cards, 2026 Frontier Dossiers & SOTA Snapshots (`[B-Official Docs & Paper]`)

Commercial model revisions, safety protocols, and leaderboard standings drift rapidly. This section summarizes the architectural paradigms and guardrails of **10 closed-source families (17 systems)**, while pinning volatile metrics and pricing in [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) (reference date **`2026-12-08`**) under Chapter 14's disclosure rules.

### 2.1 Closed-Source Technical Reports & System Cards Ledger (10 Families / 17 Systems)

| Family | Flagship Systems / Primary Citations | Core Architecture, Streaming Protocol & Safety Guardrails | Verified Pricing, Key Evals & Lifecycle Boundaries |
| :--- | :--- | :--- | :--- |
| **1. OpenAI** | **GPT-4o System Card** (`arXiv:2410.21276`); **`gpt-realtime-2.1`** (2026-07-06); **`gpt-live-1.1` & `Quip`** (2026-11-19) | **GPT-4o** established native E2E audio/vision/text transformers and four audio safety pillars: unauthorized voice-cloning defense (preset voices + streaming output voice-checker), speaker-ID refusal (except canonical historical speeches like Gettysburg Address), ungrounded trait-attribution refusal, copyrighted singing/music blocking, and Preparedness evaluation. Late-2026 splits into two routes: **Route 1** monolithic 128K S2S (`gpt-realtime-2.1`, Remote MCP, `reasoning.effort`); **Route 2** decoupled full-duplex voice frontend (`gpt-live-1.1` + pluggable `GPT-6 Astra` backend, WebRTC Standby `session.idle_timeout_s` 5–60 s, split safety) | `gpt-realtime-2.1` bills tokens (`$32` in / **`$0.40` cached in** / `$64` out per 1M audio tokens; `-mini`: `$10/$0.30/$20`); `gpt-live-1.1` uses two-tier billing: **`$0.05/min` active voice frontend** (`$0.02/min` paused standby only) **plus separate backend LLM token billing** (**`~$0.058/min`** cached 10-turn all-in); `gpt-live-1` hits **81.7%** on $\tau^3$-Voice; `GPT-Realtime` reaches **0.600** Pass@1 on FDB v3 |
| **2. Google DeepMind** | **Gemini 1.5** (`2403.05530`); **Gemini 2.5** (`2507.06261`); **`gemini-3.8-live`** (2026-09-15); **`gemini-4-live`** (2026-12-02); Vertex Suite | **1.5** pioneered 1M–2M sparse MoE long-context audio (11–19 h audio NIAH >99%; generalist matched specialist ASR on FLEURS/CoVoST-2). **2.5** established LLM-native speech token output with natural-language prosody steering (~4.7 MOS, 80+ langs). **3.8 Live** standard mode (and **4 Live** default/`MINIMAL`) supports both `BLOCKING` and `NON_BLOCKING` tools with `INTERRUPT / WHEN_IDLE / SILENT` response scheduling, whereas **extended-thinking** (`3.8-live-extended-thinking` and **4 Live** `LOW/MEDIUM/HIGH`) allows **`behavior: NON_BLOCKING`** only (disabling response scheduling) and tracks `server_content.interaction_status` (`IN_PROGRESS`/`IDLE`); both keep `proactive_audio` permanently enabled and remove 2.5's `enable_affective_dialog`. **4 Live** blends Gemini 3 Pro + 4 Hydrogen (128K in / 64K out), restores 4-tier `thinking_level`, and introduces **Proactive Video**; Vertex adds `Chirp 3`, `Lyria 2`, `Veo 3.1` | **`gemini-4-live`** achieves **`0.39 s`** TTFA, **`79.6%`** official Tau Voice v2 (up from 65.1% on 3.8 Live), and **`~$0.023/min`** combined audio (Live API lacks context caching; use `contextWindowCompression`). `3.8-flash-tts`: `$9/1M` (`$18` from 2027); `-lite-tts`: `$6/1M` (`$12` from 2027). Lifecycle: `gemini-2.5-flash` auto-routed to `3.5-flash-lite` on 2026-12-01 |
| **3. Amazon** | **Nova Sonic v1** → **Nova 2 Sonic** → **Nova 2.5 Sonic** (2026-10-05) | AWS Bedrock unified encoder + multimodal LLM + speech renderer behind a single bidirectional RPC (`InvokeModelWithBidirectionalStream`), featuring native barge-in, prosody adaptation, tunable pause sensitivity (`low`/`medium`/`high`), and Strands Bidi async non-blocking tools; **2.5 Sonic** expands to **256K context** / 64K output across 7 polyglot languages | Audio `$3/1M` in / `$12/1M` out, text `$0.33/$2.75` (**`$0.025–$0.042/min`** standard 10-turn workload; identical pricing across 2 and 2.5); strong WER robustness on MLS and noisy AMI |
| **4. Apple** | **AFM 2025** (`arXiv:2507.13575`) + **SpeLangy** (`2510.20860`) / **SALAD** (`2510.13632`) / **DDSD** | **Truth-boundary guardrail**: `arXiv:2507.13575` documents Apple's **text + vision** architecture only (on-device ~3B with cross-layer KV-cache sharing, 2-bit QAT & dynamic LoRA; server Parallel-Track MoE on Private Cloud Compute) — it discloses **no native end-to-end speech encoder/decoder**. Companion public SpeechLM research appears separately in **`SpeLangy`** (3.8B data-centric pre-training beats 3x larger models by +10.2% on Spoken QA), **`SALAD`** (active cross-distillation cuts speech data >10x while fighting forgetting), and **`DDSD`** (device-directed speech detection) | On-device Swift Foundation Models incur zero API cost; always separate `2507.13575` vision/text lessons from `SpeLangy`/`SALAD` speech results |
| **5. xAI** | **Grok Voice 3.0** (`grok-voice-think-fast-1.0`) | Native bidirectional full-duplex S2S exposed via an OpenAI-Realtime-compatible WebSocket (`wss://api.x.ai/v1/realtime`), offering server VAD, barge-in, telephony DTMF recognition, live Web/X Search, Remote MCP, 20–25+ languages, 5 expressive voices, and enterprise Zero Data Retention (ZDR) | Direct API **`$0.08/min`** (+10% US regional surcharge where applicable); **`67.3%`** on $\tau^3$-Voice (Retail 62.3 / Airline 66.0 / Telecom 73.7); **`0.430`** FDB v3 Pass@1 |
| **6. Mistral** | **Voxtral 3 Commercial Stack** (2026-10-20) | Three-component enterprise hybrid stack: **(1) Transcribe 3** (Mini 4B / Small 4 bidirectional + Realtime causal encoder w/ Ada-RMS Norm latency conditioning & built-in semantic VAD/EOT, 50+ langs & keyphrase biasing); **(2) Mini TTS 3** (35+ langs / 50+ dialects, **~90 ms TTFA**, zero-shot & 30-min Pro cloning); **(3) Voice Agent SDK** (LiveKit WebRTC/SIP + tool calling) | EU cloud pricing: Mini batch `$0.003–$0.0035/min`, Realtime `$0.008/min`, Mini TTS 3 `$13–$14.30 / 1M` chars, full Voice Agent up to `~$0.08/min`. Open-weight split: `Voxtral-Mini-4B-Realtime-2602` (`2602.11298`) is Apache-2.0, while `Voxtral-4B-TTS-2603` is **CC-BY-NC-4.0** |
| **7. ByteDance Seed** | **Seed-LiveInterpret 2.0** (`arXiv:2507.17527`); **Seeduplex / SeedRealtime** (2026-08-05, official blog) | **LiveInterpret 2.0** replaces ~10 s cascades with an E2E full-duplex MLLM + two-stage RL (chunk-latency process reward + global translation outcome reward) for live ZH↔EN zero-shot voice-cloned simultaneous interpreting. **Seeduplex / SeedRealtime** jointly ingests raw audio + **~2 FPS video frames** to replace external VAD and enable proactive visual interjection | LiveInterpret 2.0 cuts S2ST latency **~70%** (~10 s → ~3 s; RealSI FLAL ~2.37 s; >70%–74% human accuracy); SeedRealtime reduces latency **~250 ms** and cuts noisy false triggers by **50%**; commercial via Volcano Engine / Doubao |
| **8. MiniMax** | **Speech 2.5 / Speech 2.6** (succeeding `Speech-02` `2505.07916`) | Systems-oriented voice-agent TTS expanding to **40+ languages** at **<250 ms** streaming latency; adds **Fluent LoRA** ~10 s cloning robust to disfluent prompts plus built-in native Text Normalization (URLs, phone numbers, IPs, dates, currencies without brittle regex preprocessing) | **`$60 / 1M` chars (Turbo)** to **`$100 / 1M` chars (HD)**, with long-form async batching and sentence timestamps |
| **9. ElevenLabs** | **Eleven v4 / v4 Turbo**; **Scribe v3 / Live Medical**; **ElevenAgents** | **v4 family** supports **90+ languages**, 10,000-char context, multi-speaker dialogue, inline emotion tags, IPA phonemes, and consent-gated IVC/PVC cloning. **Scribe v3** delivers 90+ language streaming/batch ASR with word timestamps, diarization, non-speech event tags, and clinical **`Live Medical`** | `v4 Turbo` ~100 ms median TTFA (`Flash v2.5` ~75 ms); `v4` >1,300 Elo on Voice Arena; TTS `$0.08/1k` (v4) / `$0.04/1k` (Turbo); `Scribe v3` **`$0.20–$0.38 / audio hour`** |
| **10. Lifecycle & Negative Guardrails** | **Hume AI (EVI / Octave)**; **Meta Llama 4 Scout / Maverick** | **Hume AI permanently shut down EVI & Octave TTS on `2026-11-13` (12:01 a.m. EST)**, pivoting to Expression Measurement; retain strictly as a vendor-lock-in case study. **Meta Llama 4** open checkpoints contain **NO native audio encoder** (vision+text only); voice apps require an external audio encoder or ASR cascade | Exclude Hume AI from all new production stacks; cite Meta's official blog/model card (2025-04) for Llama 4 and never cite the admin-removed preprint |

### 2.2 Seven Live-Verified 2026 Frontier Quantitative Dossiers

1. **`Step-Audio-R1.5` (`arXiv:2604.25719`)**: 32B **text-output (`AQTA`)** model with **closed weights** (Apache-2.0 covers code and evals only). Diagnoses the "Verifiable Reward Trap" where pure RLVR collapses spoken understanding into rigid multiple-choice answers, shifting to rubric-based generative-RM **Audio RLHF** for empathetic text replies (speech-output prosody RLHF belongs to `StepAudio 2.5` `2605.23463`). Scores **`77.97`** across 8 benchmarks (Big Bench Audio S2T **`98.30`**, `MMSU` **`79.03`**, `MMAU` **`77.90`**, `Audio MultiChallenge` **`41.15`**); keep distinct from `Step-Audio-R1.1`'s Dual-Brain streaming architecture.
2. **`Qwen3.5-Omni` (`arXiv:2604.15804`)**: Closed-API family (`Plus`/`Flash`/`Light`; exact total parameters undisclosed). Both Thinker and Talker interleave **3:1 Gated DeltaNet + Full Attention MoE** layers (supporting **256K** AV context) with **ARIA** adaptive rate-interleaving alignment. Table 5 reports `Plus` at `MMAU` **`82.2%`**, `MMAR` **`80.0%`**, `MMSU` **`82.8%`**, `VoiceBench` **`93.1`**, `Daily-Omni` **`84.68%`**, and `Video-MME (w/ audio)` **`83.7%`**.
3. **`DuplexSLA` (`arXiv:2605.20755`)**: Single ~7B LLM backbone running a **160 ms shared-clock 3-channel formulation** (continuous user audio, discrete assistant audio, and a $\le 10$ tokens/chunk text action channel with zero external VAD). On 2,100-case `DuplexSLA-Bench`, achieves **`85.56%`** live tool accuracy at **`0.64 s`** latency (**4.3x faster** than cascaded `2.77 s`) and **`98.33%`** backchannel accuracy.
4. **`AdaptDuplex` (`arXiv:2609.29217`)**: Adds explicit duplex protocol tokens to open-weight `Qwen3-Omni`, enabling **training-free runtime logit-bias control** along the latency-interruption frontier. Reaches **`0.985` TOR @ `0.131 s`** on FDB v1 interruption and **`69.6–72.9`** Final score on bilingual human `HumDial-FDBench`.
5. **`Self-Listening` (`arXiv:2609.05592`)**: Feeds **only the actually played output waveform** back into the speech input stream on a playback-causal timeline, closing the neural asynchronous-playback anchoring gap. Lifts `AnchorSpeech` post-barge-in accuracy from **`7.8%` to `73.0%`** (+65.2 pp), beating `GPT-Realtime-2.1` by >29 pp.
6. **`Speculative Listening` (`arXiv:2611.06982`)**: Audits the "Silence Hypothesis" in chunk-interleaved duplex SLMs: **`95.3%`** of incoming chunks leave target outputs unchanged, and **`88%`** of divergences appear on the very first token. Training-free lossless silence pre-drafting plus a cross-chunk hypothesis pool delivers **`2.6x–2.8x`** speak speedup, up to **`23.4x`** tool-call speedup, and **`-73%`** decoding delay (74–241 ms) on `TickTock-Bench`.
7. **`Ava Zero` ($\tau^3$-Voice Split Reconciliation & Modular Evidence)**: Built by Avartha as a specialized modular voice agent (**`Qwen-ASR` + `DeepSeek-V4.1-Flash` + `Fish Audio` TTS**), showing that tightly orchestrated modular stacks can surpass monolithic S2S APIs on policy-strict enterprise tool chains. Official splits reconcile cleanly: **`91.0%`** on the **English 3-domain standard split** (Retail 83.3 / Airline 94.0 / Telecom 95.6) vs **`86.0%`** on the **6-language multilingual split**.

### 2.3 Core Like-for-Like SOTA Matrices (`reports/snapshots/2026-12.json`)

#### Matrix A: Open ASR Leaderboard (Legacy 8-Set vs. 2026 9-Set & EN/ZH Unified Frame)

The legacy eight-set evaluation ([Table 3](https://arxiv.org/html/2510.06961v1)) includes AMI, Earnings22, GigaSpeech, LibriSpeech clean and other, SPGISpeech, TED-LIUM v3 and VoxPopuli. In the revised suite, URGENT24 and Voice Arena Monsoon replace some of these splits.

The [26 June 2026 Qwen3-ASR-1.7B-hf card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) follows the [removal of TED-LIUM v3](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard/blob/main/init.py). Its seven WERs in the column order AMI, Earnings22, GigaSpeech, LibriSpeech clean and other, SPGISpeech and VoxPopuli give `(9.26 + 9.88 + 7.25 + 1.24 + 2.92 + 2.58 + 5.99) / 7 ≈ 5.59%`. Exclude this mean from both rankings. The revised seven public sets used for throughput are different.

[Open ASR v1.18.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) averages WER over nine sets, including two hidden sets. The H200 RTFx column pools only the seven public sets. [IBM Table 6](https://arxiv.org/html/2609.20104v1) reports a separate H100 run with batch size 128, greedy decoding and a first-stage checkpoint. The two Granite speeds do not isolate a hardware effect.

| Model (Params) | Architecture | Legacy 8-Set WER (%) $\downarrow$ | 2026 9-Set / `URGENT24` (%) $\downarrow$ | RTFx $\uparrow$ | License & EN/ZH Unified Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Cohere Transcribe 2** (2.0B / Nano) | Enc-Dec | — | **4.97** / **6.77**, Nano 5.77 / 9.82 | H200 8,718 / **20,472** | Apache-2.0; 2026 9-set and noise-robust accuracy leader |
| **IBM Granite Speech 5.0 TurboCTC** (470M) | Conformer / TurboCTC | — | 7.41 / 11.79 (EN-v1 board) | H100 13,715 / H200 21,435 | `arXiv:2609.20104`, Apache-2.0; October nine-public-set mean 5.51% ([multilingual card](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)) and seven-set mean 5.72% (robust FT, Table 3) |
| **Qwen3-ASR-1.7B** (1.7B) | AuT / Qwen3 LLM | — | 6.15 / 9.93 | H200 836 | Apache-2.0; LS-other **3.38%** / AISHELL-2 **2.71%** / SpeechIO **2.88%** (`2601.21337`) |
| **NVIDIA Canary-Qwen-2.5B** (2.5B) | FastConformer / Qwen | 5.63 | — | A100 418.28 | **CC-BY-4.0** (commercial-clean 8-set hybrid LLM-ASR anchor) |
| **IBM Granite-Speech-3.3-8B** (8B) | Conformer / Granite | 5.74 | — | A100 145.42 | Legacy eight-set run |
| **NVIDIA Parakeet-TDT-0.6B** (v2 / v3) | FastConformer / TDT | 6.05 / 6.32 | — / 6.95 (`URGENT24` 11.50) | A100 v2 3,386.02, v3 3,332.74 / H200 v3 14,320 | **CC-BY-4.0**; v3 spans 25 EU langs (H200 measured `14,320x`) |
| **Microsoft Phi 4 Multimodal Instruct** (5.6B) | Conformer / MoLoRA | 6.02 | — | A100 151.1 | **MIT** |
| **OpenAI Whisper-large-v3** (1.55B) | Transformer Enc-Dec | 7.44 | 8.24 / 13.73 | A100 145.51 / H200 471 | **MIT**; v3 unified LS-other 3.97% / AISHELL-2 5.06% / SpeechIO 7.56% |

Mandarin 4-dataset unified average CER (AISHELL-1/2 plus two WenetSpeech splits; `2501.14350` & `2603.10420`): **`FireRedASR2-LLM` 2.89%**, `FireRedASR-LLM (8.3B)` **3.05%**, `FireRedASR-AED (1.1B)` **3.18%**, `Seed-ASR` **3.33%**, `SenseVoice-L` **4.47%**, `Paraformer-Large` **4.56%**, `Whisper-large-v3` **9.86%**.

#### Matrix B: Zero-Shot TTS (`Seed-TTS-Eval`) & Neural Codec Reconstruction (`LibriSpeech test-clean`)

Both tables below consolidate former 8-column layouts into compact 5- to 6-column views with zero data loss for clean web and PDF rendering:

| Zero-Shot TTS Model (Scale / Open) | `test-en` WER $\downarrow$ / SIM-o $\uparrow$ | `test-zh` CER $\downarrow$ / SIM-o $\uparrow$ | `test-hard` CER $\downarrow$ | License & Scope Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Human (Ground Truth)** (—) | 2.14 / 0.734 | 1.26 / 0.755 | — | Human read-speech reference floor |
| **Qwen3-TTS-12Hz-1.7B-Base** (1.7B / Yes) | **1.24** / — | 0.77 / — | — | Apache-2.0 (`2601.15621`); 10-lang SIM in paper Tab. 6 |
| **CosyVoice 3-1.5B RL (Tab. 4)** (1.5B / Yes) | 1.45 / 0.695 | **0.71** / 0.775 | **5.66** | Apache-2.0 (`2505.17589`); `test-hard` SIM-o 0.750 (WavLM scale; ERes2Net 0.810) |
| **VoxCPM2 (48 kHz Tokenizer-Free)** (2.0B / Yes) | 1.84 / **0.753** | 0.97 / **0.795** | 8.13 | Apache-2.0 (`2606.06928`); verified Seed-TTS-Eval only |
| **F5-TTS** (0.3B / Yes, NC weights) | 1.83 / 0.647 | 1.56 / 0.741 | 8.67 | MIT code; weights tainted by original Emilia NC (`L05`) |
| **IndexTTS 2** (1.5B / Yes) | 2.23 / 0.706 | 1.03 / 0.765 | 7.12 | Bilibili scale and non-compete clauses (`L10`) |
| **VibeVoice-1.5B** (1.5B / Yes, 90 min) | 3.04 / 0.689 | 1.16 / 0.744 | — | Long-form multi-speaker continuous-latent TTS (`2508.19205`) |

| Neural Codec (Causality) | Frame Rate / Bitrate | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS / SIM $\uparrow$ | dWER / Recon WER (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MOSS-Audio-Tokenizer (16-cb)** (Causal 80 ms) | 12.5 Hz / 2.00 kbps | **3.41** | **0.96** | — / **0.95** | — (Apache-2.0, `2602.10934`) |
| **Qwen-TTS-Tokenizer-12Hz (16-cb)** (Causal) | 12.5 Hz / 2.20 kbps | 3.21 self-report, [3.19 in MOSS Table 2](https://arxiv.org/pdf/2602.10934#page=8) | **0.96** | **4.16** / **0.95** | — (Apache-2.0) |
| **Mimi (16 / 8 / 6-cb)** (Causal) | 12.5 Hz / 2.20 · 1.10 · 0.83 kbps | 2.88 / 2.26 / 1.99 | 0.94 / 0.90 / 0.89 | 3.87·3.50·3.43 / 0.87·0.70·— | — / 6.91 / — (CC-BY-4.0) |
| **X-Codec 2.0 (FSQ 65536)** (Non-causal) | 50.0 Hz / 0.80 kbps | 2.43 | 0.92 | 4.13 / 0.82 | 2.47 (HuBERT-L; NC weights `L05`) |
| **XY-Tokenizer (8-RVQ)** (Non-causal) | 12.5 Hz / 1.00 kbps | 2.41 | 0.91 | 3.98 / 0.83 | Author subset `2.49`; Seed-EN/ZH `2.14/2.24` (`source-authority.md`) |
| **FocalCodec-S@50-65k** (Causal 80 ms) | 50.0 Hz / 0.80 kbps | — (omitted) | — | 3.85 / **0.970** | 3.68 (Whisper-s) |
| **ZipCodec** (Causal 160 ms) | **6.25 Hz** / 0.80 kbps | — (omitted) | — | **3.89** / — | **2.83** (Whisper-s) |

#### Matrix C: Audio Reasoning, Full-Duplex Voice Agents & Omni Benchmarks

The table below slims the former 9-column grid to 6 readable columns while retaining every verified score and explicit evaluation mode:

| Model (Open Status) | MMAU / MMAR (%) | VoiceBench / BB-Audio (S2T) | WorldSense (%) | Daily-Omni (%) | Video-MME (Explicit Mode) & Extra Anchors |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3.5-Omni-Plus** (Closed) | **82.2** / 80.0 | **93.1** / — | 62.8 | 84.68 | 83.7 (w/ audio); MMSU 82.8 |
| **Gemini 3.1 Pro (Preview)** (Closed) | 81.1 / **83.7** | 88.9 / — | **65.5** | 82.79 | — (Gemini 3 Pro: **88.6** w/o sub) |
| **Step-Audio-R1.5 (32B)** (Closed) | 77.9 / — | — / **98.30** | — | — | 8-bench avg 77.97; Audio MC 41.15; MMSU **79.03** |
| **Step-Audio-R1** (Open) | 77.7 / — | — / **98.7** | — | — | Early open audio-reasoning anchor |
| **Qwen3-Omni-30B-A3B-Thinking** (Open) | 75.4 (Inst 77.5) / 66.4 | 88.8 (Inst 85.5) / — | Think —, Inst 54.0 | 73.60 | Inst: MMAU-Pro 62.9, Video-MME 70.5 (w/o sub); closed Flash 77.6 / 89.5; Apache-2.0 |
| **MiniCPM-o 4.5 (9B)** (Open) | — / — | — / — | 55.7 | **80.2** | [84.7](https://arxiv.org/html/2604.27393v1) (Short w/ audio); edge full-duplex anchor |
| **LongCat-Flash-Omni (560B/27B)** (Open) | — / — | — / — | 60.89 | — | 78.2 (w/ audio); OmniBench **61.38** |
| **Audio Flamingo Next (AF-Next)** (Open) | 75.76 / 63.0 | — / — | — | — | `2604.10905`; MMAU-Pro **58.7** |
| **Audio Flamingo 3 (7B +Think)** (Open) | 74.26 / 60.1 | — / — | — | — | MMAU-Pro 51.7; NVIDIA OneWay NC (`L12`) |
| **MiMo-Audio-7B-Instruct** (Open) | 74.70 (v05.15.25 test-mini) / — | — / 72.9 | — | — | [Sound](https://sakshi113.github.io/mmau_homepage/) alone scores 81.68 |
| **Qwen2.5-Omni-7B** (Open) | 65.60 (v05: 71.0+) / 56.7 | 74.12 / 54.2 | 45.4 | 62.07 | 64.3 (w/o sub) / 72.4 (w/ sub); Apache-2.0 |

Key Full-Duplex, Voice Agent & Long-Audio anchors:

- **Full-Duplex-Bench v1 / v1.5 / v2 / v3**: In v1, `NVIDIA PersonaPlex` achieves **0.070 s** smooth latency (Smooth TOR `0.992`), while `NemotronLabs VoiceChat (11B)` lowers pause false takeover to **0.153** (synth) / **0.255** (CANDOR) and hits **93.0%** v1.5 backchannel resumption; v2 adds streaming multi-turn automated examination; v3 shows `GPT-Realtime` at **0.600** Pass@1 / **0.876** tool selection vs cascaded **0.450** / 10.12 s / 33.0% interruption.
- [VoiceAgentBench Table 3](https://arxiv.org/html/2510.07978v1) · Qwen2.5-Omni 7B scores 99.75% TS and 1.25% PF on single-tool calls. Mean PF across three tasks is 0.51%.
- **$\tau^3$-Voice**. Group the [submissions](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf/web/leaderboard/public/submissions) by user simulator. On v1.1, Ava Zero (English) and phonic-1.1 score 91.0% and 89.9%. On v1.0, gpt-live-1 and the LiveKit cascade score 81.7% and 31.2%. The LiveKit system uses Nova-3, GPT-4.1 and Aura. The FDB-v3 cascade uses different components.
- **Choosing the duration and task.** [AudioMarathon](https://arxiv.org/abs/2510.07293) uses clips lasting 90–300 s. For material on the scale of an hour, see BLAB (`2505.03054`) and VoiceGiraffe (`2605.27976`, 55.2 min on average). To test whether a system retains instructions over several spoken turns, use Audio MultiChallenge (`2512.14865`). For full-duplex dialogue, see Full-Duplex-Bench v2 (`2510.07838`).

### 2.4 Commercial Voice API vs. Self-Hosted GPU Unit Economics (`2026-12`)

All rows normalize to a **5.0-minute, 10-turn workload**: 40% user speech, 40% agent speech, 20% silence, 20% barge-in TTS waste, 2,040 synthesized characters, and a 1,000-token system prompt:

| Architecture & Representative Stack | Transport | All-In Cost (USD/min) | Dominant Cost Driver & Engineering Warning |
| :--- | :--- | :---: | :--- |
| **Budget WebRTC cascade** (AssemblyAI + GPT-4o-mini + Aura-2) | WebRTC | **`$0.016–$0.020`** | TTS drives ~65% of cost; text LLM often < 5% |
| **Standard PSTN cascade** (Flux/Scribe v3 + GPT-5-mini + v4 Turbo + SIP) | PSTN/SIP | **`$0.035–$0.046`** | TTS (~40%) + telephony trunk (~25%); heavy barge-in adds 15%–35% TTS waste |
| **Mistral `Voxtral 3` EU cascade / Agent stack** | WebRTC/SIP | **`$0.015–$0.080`** | Realtime STT `$0.008/min`, Mini TTS 3 `$13–$14.30/1M` chars, managed Agent up to `~$0.08/min` |
| **Google `gemini-4-live`** (2026-12-02) | WebRTC/WS | **`$0.029–$0.0423`** (1-turn floor `~$0.023`) | 0.39 s TTFA; shares `$3/$12` per 1M audio token rate with `3.8-live`; lacks cache so use `contextWindowCompression` |
| **Google `gemini-3.8-live` / AWS `Nova 2.5 Sonic`** | WebRTC/SIP | **`$0.025–$0.0423`** | Audio pricing converges at `$3 in / $12 out` per 1M tokens; Nova 2.5 keeps price at 256K ctx |
| **OpenAI `gpt-live-1.1`** (2026-11-19) | WebRTC/SIP | **Cached all-in `~$0.058`** (`$0.050` front + backend) | `$0.050/min` covers voice frontend only (`$0.020` paused standby); delegated backend LLM tokens billed separately |
| **xAI `Grok Voice 3.0`** | WS (Realtime-compat) | **`$0.080`** | Includes Web/X Search & Remote MCP; +10% US regional surcharge where applicable |
| **OpenAI `gpt-realtime-2.1` (prefix cache hit)** | WebRTC | **`$0.043136`** | The 5-minute, 10-turn example in `E12-13` assumes all audio history and repeated system prompts hit the cache. Actual usage can vary. |
| **OpenAI `gpt-realtime-2.1` (all cache misses)** | WebRTC | **`$0.1520`** | Pricing all 16,200 historical audio tokens at the full rate yields `3.52×` the cached total in this example. The ratio varies with turns and usage. |
| **Self-hosted PersonaPlex-7B FP16** (1xH100, 35% util.) | WebRTC | **`$0.033–$0.042`** | HBM bandwidth caps concurrency at 4–5 calls/GPU; unquantized offers no savings |
| **Self-hosted `vLLM-Omni` FP8 disaggregated** (1xH100, 35% util., excl. staff) | WebRTC | **`$0.0033–$0.0048`** | Sustains 35–50 streams/GPU; adding `$15,000/mo` MLOps labor sets breakeven at **278k / 517k / 1.071M min/mo** |

---

## 3. Four-Layer Open-Source License Audit & 25 High-Risk License Traps (`L01`–`L25`, `[A-Source Verified]` / `[B-Official Docs & Paper]`)

Relying solely on a GitHub root `LICENSE` badge exposes commercial deployments to legal risk. Paired with [`upstream/fetch_upstreams.py`](../upstream/fetch_upstreams.py), [`SOURCES.lock.json`](../SOURCES.lock.json) audits every repository across **four layers**: **(1) code x (2) weights x (3) training-data inheritance x (4) embedded dependencies**.

### 3.1 `SOURCES.lock.json` Taxonomy & Five-Tier Fetch Policy

The lockfile [`SOURCES.lock.json`](../SOURCES.lock.json) spans nine domains (Cat 1–Cat 9), with live counts and 40-hex SHAs authoritative in [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md).

Its fetcher enforces a **five-tier gate**: `permissive`, `weak_copyleft`, **`strong_copyleft`** (refused by default to block GPL-3.0 / AGPL-3.0 contagion), `non_commercial_research`, and `closed_api_metadata_only`, checking out source code only while excluding 42 binary suffixes.

Distinguish read-only source checkout clearance from production deployment rights. Repositories such as `open-mmlab/Amphion` and `KwaiVGI/LivePortrait` hold MIT source trees (`permissive` for source inspection), yet shipping companion `Emilia` weights (`L05`) or bundled `InsightFace` detectors (`L11`) still triggers non-commercial traps.

| Category | Domain | Representative Four-Layer License Patterns |
| :-: | :--- | :--- |
| **Cat 1** | Audio Encoders, Neural Codecs & Tokenizers | Mimi (MIT/Apache + CC-BY-4.0), EnCodec/X-Codec 2.0 (MIT + CC-BY-NC), NeuCodec (full Apache-2.0), Stable Codec (`<$1M ARR`) |
| **Cat 2** | Open Omni-Modal & End-to-End S2S Models | Qwen2.5-Omni size split, Gemma 4 shift & audio subset, LFM2/3 `<= $10M` cap, Baichuan `<1M DAU`, AF/Freeze-Omni NC |
| **Cat 3** | ASR, TTS, Music, SFX & AV Generation Models | Emilia NC contagion, NeMo commercial fix, Higgs/Kitten/Supertonic weight caps, HunyuanVideo-Foley geo-ban, SongBloom switch |
| **Cat 4** | Training, Fine-Tuning & RL Frameworks | `ms-swift`/`verl-omni`/`Lhotse`/`TRL` Apache-2.0; `Unsloth` core vs AGPL-3.0 Studio UI split |
| **Cat 5** | Serving & On-Device Inference Runtimes | `vLLM`/`SGLang`/`llama.cpp`/`whisper.cpp` mostly Apache-2.0/MIT; inspect loaded weights and container EULAs separately |
| **Cat 6** | Voice Agents, Full-Duplex, VAD & Turn Detection | `livekit/turn-detector` lock-in, `TEN` non-OSI clauses, `pyannote` gated commercial OK, `NemotronLabs VoiceChat` OpenMDW v1.1 |
| **Cat 7** | Evaluation Frameworks, Benchmarks & Metrics | `MMAR` (Apache-2.0), `EmoBox` (MIT), `Full-Duplex-Bench` (CC-BY-NC), `dynamic-superb` missing root LICENSE |
| **Cat 8** | Safety, Watermarking, Forensics & Avatars | `AudioSeal`/`WavMark`/`SilentCipher` unified MIT; `LivePortrait`/`Ditto` InsightFace; `Audio2Face-3D-SDK` emotion clause |
| **Cat 9** | Enhancement, Editing, VC, Clinical & Bioacoustics | **`Seed-VC` GPL-3.0 strong copyleft**, `LLaSE-G1` transitive NC, `XTTS-v2`/`VoiceCraft` CPML, `HeAR` HAI-DEF, `BirdNET 3.0+` Apache-2.0+AUP |

### 3.2 Three Major "False Non-Commercial" Claims Corrected (Commercial OK)

Direct model-card auditing overturned three widespread community claims that mislabeled commercially usable assets as non-commercial:

1. **`NVIDIA Streaming Sortformer v2 / v2.1` & `Canary-Qwen-2.5B`**: `Streaming Sortformer v2` (`2507.18446`) is **`CC-BY-4.0`**, **`v2.1`** is **`NVIDIA Open Model License`**, and `Canary-Qwen-2.5B` is **`CC-BY-4.0`**. Only legacy offline `Sortformer v1` and `Canary v1` were `CC-BY-NC-4.0`.
2. **`pyannote/speaker-diarization-3.1` & `community-1`**: `3.1` weights are **`MIT`** and `community-1` weights are **`CC-BY-4.0`**. Hugging Face authentication gating (`HF_TOKEN`) is a compliance gate, **NOT a non-commercial restriction**.
3. **`Emilia-YODAS` (`2501.15907`, 114k+ h)**: Built from CC-licensed YODAS2 audio under **`CC-BY-4.0`**. It is commercially clean **strictly when isolated from original NC `Emilia` (`2407.05361`)** in the data pipeline.

### 3.3 Complete 25 High-Risk Four-Layer License Traps (`L01`–`L25`)

Use this checklist as a mandatory pre-launch legal gate across speech, omni, audio generation, edge TTS, and vertical clinical/bioacoustic stacks:

| ID | Project / Repository | Code License | Hidden Weight / Data / Dependency / Geo Trap | Commercial Compliance Guidance |
| :-: | :--- | :--- | :--- | :--- |
| **L01** | `QwenLM/Qwen2.5-Omni` | Apache-2.0 | **Same-repo size split**: `7B` is Apache-2.0, but **`3B` uses Qwen Research License (NC)** | Deploy `7B` or fully Apache-2.0 `Qwen3-Omni-30B-A3B` in production |
| **L02** | `google-deepmind/gemma` | Apache-2.0 | **Generational & modality boundary**: `Gemma 3n` uses custom AUP; **`Gemma 4` moved to Apache-2.0**, but **only `E2B`/`E4B`/`12B Unified` support native audio** (`26B-A4B`/`31B` are vision+text only) | Upgrade edge products to audio-capable Gemma 4 sizes to drop custom AUP overhead |
| **L03** | `Mistral Voxtral` (`mistral-common`) | Apache-2.0 | **Same-family modality split**: `Voxtral-Mini-4B-Realtime` ASR/understanding models are Apache-2.0, while **`Voxtral-4B-TTS` is CC-BY-NC-4.0** (due to EARS/CML-TTS provenance) | Deploy ASR via `mistral-common` + `vLLM`; license TTS separately or use `Qwen3-TTS`/`CosyVoice 3` |
| **L04** | `NVIDIA/NeMo` (**Corrected**) | Apache-2.0 | **Generational split**: `Parakeet-TDT v2/v3`, `Canary-1B v2`, **`Canary-Qwen-2.5B`**, and **`Streaming Sortformer v2`** are **CC-BY-4.0**; **`Sortformer v2.1`** is **NVIDIA Open Model License**; only offline `Sortformer v1` & `Canary v1` are CC-BY-NC-4.0 | Commercial ASR and streaming diarization are clean on v2/v2.1 checkpoints; avoid legacy v1 |
| **L05** | `F5-TTS` / `Spark-TTS` / `X-Codec 2.0` / `LLaSE-G1` | MIT / Apache-2.0 | **Corpus & transitive NC contagion**: pre-trained weights inherit original `Emilia` **CC-BY-NC-4.0 / NC-SA**; `ASLP-lab/LLaSE-G1` has Apache-2.0 code yet depends on NC `X-Codec 2.0` weights | Never ship tainted weights commercially; choose full-Apache-2.0 **`NeuCodec`**, **`CosyVoice 3`**, **`Qwen3-TTS`**, or **`VoxCPM2`** |
| **L06** | `EnCodec` / `AudioCraft` / `MMAudio` / `Seamless` | MIT | **Classic code/weight split**: MIT code, **CC-BY-NC-4.0** weights (`SeamlessExpressive` also gated NC) | Academic baselines only; contrast **`AudioSeal`, `WavMark`, and `SilentCipher` (all full MIT)** |
| **L07** | `livekit/turn-detector` | Apache-2.0 | **Framework-locked weights**: LiveKit Model License prohibits running weights outside LiveKit Agents | In Pipecat or custom WebRTC, use pure **BSD-2-Clause** **`pipecat-ai/smart-turn` (v3)** |
| **L08** | `TEN-framework` / `TEN-VAD` | Apache-2.0 + clauses | **Non-OSI clauses**: bans end-user device deployment and Agora-competitive usage | Require legal review; prefer pure **MIT** **`snakers4/silero-vad`** for general VAD |
| **L09** | `unslothai/unsloth` | Apache-2.0 / AGPL-3.0 | **Core vs UI split**: core Python library `unsloth/*` is Apache-2.0, while **Studio UI/CLI are AGPL-3.0** | Depend strictly on the core library in proprietary SaaS and isolate Studio UI |
| **L10** | `LTX-2` / `Fish Speech` / `IndexTTS` / `Baichuan-Omni-1.5` | Apache-2.0 / Custom | **Revenue & DAU caps**: `LTX-2` free `<$10M ARR`; `Fish S2-Pro` `<$500k`; `IndexTTS` Bilibili scale/non-compete terms; **`Baichuan-Omni-1.5` `<1M DAU`** (Baichuan Community License) | Track ARR and DAU ceilings continuously; secure commercial licenses before crossing limits |
| **L11** | `LivePortrait` / `Ditto` | MIT / Apache-2.0 | **Embedded non-commercial dependency**: bundled **InsightFace** face/landmark weights are non-commercial only | Swap in commercially clean detectors (e.g., Apache-2.0/MIT MediaPipe) before shipping |
| **L12** | `Audio Flamingo` / `Freeze-Omni` / `LLaMA-Omni` / `SongGeneration` / `NemotronLabs VoiceChat` | MIT / Apache-2.0 / Custom | **Research weights vs OpenMDW**: AF (NVIDIA OneWay NC), Freeze-Omni (VITA Research), LLaMA-Omni (ICTNLP), and `SongGeneration` (GitHub 404 as of 2026-12) are research-only NC; **`NemotronLabs VoiceChat 11B`** uses **`OpenMDW License Agreement v1.1`**, distinct from `PersonaPlex`'s NVIDIA Open Model License | Keep research-only checkpoints to benchmarks; compare NVIDIA Open Model License vs OpenMDW v1.1 terms with legal before commercial duplex deployment |
| **L13** | `pyannote-audio` / `sam-audio` (**Corrected**) | MIT / SAM License | **Gated commercial-OK vs custom AUP**: `pyannote 3.1` (**MIT**) and `community-1` (**CC-BY-4.0**) require `HF_TOKEN` acceptance yet **allow commercial use**; `sam-audio` binds Meta's custom **SAM License** | Provision `HF_TOKEN` cleanly in CI/CD for `pyannote`; clear SAM AUP & trade compliance separately |
| **L14** | `asvspoof5` / `dynamic-superb` | **No root LICENSE** | Missing root license defaults to all rights reserved; underlying datasets mix CC0, GPL, and NC terms | Keep strictly inside internal academic evaluation; never bundle into commercial releases |
| **L15** | `Liquid AI LFM2 / 2.5 / 3-Audio` | Custom | **`LFM Open License v1.0` revenue cap**: free commercial use ONLY if org annual revenue **`<= $10M USD`** | Larger organizations must purchase commercial rights; startups should retain annual revenue compliance records |
| **L16** | `Boson AI Higgs Audio v2 / v3` & Tokenizer | Custom / Llama 3 | **Creator/community weight restrictions**: custom Non-Commercial / Community weight license plus Meta Llama 3 terms | Do not treat as standard MIT/Apache; secure commercial API or enterprise licensing from Boson AI |
| **L17** | `Stability AI Stable Codec` / `Stable Audio Open & Small` | MIT / Community | **Stability revenue threshold**: MIT code vs **Stability AI Community License** weights (**`<$1M ARR`** free commercial cap) | Register under Community License below `$1M` ARR; purchase enterprise license above threshold |
| **L18** | `Tencent HunyuanVideo-Foley` | Hunyuan Community | **Explicit geographic ban & MAU cap**: Tencent Hunyuan Community License **excludes EU, UK, and South Korea** plus a 100M MAU cap | Do not ship weights in global products serving EU, UK, or South Korean users |
| **L19** | `ThinkSound` / `TangoFlux` / `AudioX` | Apache-2.0 / Research | **Compound component & data contagion**: research/NC limits plus bundled **Stable Audio VAE** and **WavCaps (BBC SFX NC)** data inheritance | Restrict to academic V2A/T2A baselines; retrain with clean VAE and cleared SFX corpora for commercial use |
| **L20** | `SongBloom` | **Mid-flight license switch** | **Retroactive tightening**: relicensed after launch from Apache-2.0 to **`MIT-NC`** (non-commercial) | Pin immutable commit SHAs and re-audit live upstream `LICENSE` files rather than relying on launch posts |
| **L21** | `CrisperWhisper` | MIT / Custom | **Clinical/commercial weight split**: MIT inference code vs **Nyra Health Non-Commercial Research License** weights | Restrict to verbatim-timestamp academic work unless licensed directly from Nyra Health |
| **L22** | `Supertonic-3` / `KittenTTS v2` / `NeuTTS` / `Pocket-TTS` | MIT / Apache-2.0 | **Edge TTS weight fragmentation**: `Supertonic` uses **BigScience Open RAIL-M** (use restrictions); `KittenTTS v2` uses **Stellon Labs Community License**; `NeuTTS` splits `Air` (Apache-2.0) vs `Nano/2E` (revenue-capped); `Kyutai Pocket-TTS` is gated **CC-BY-4.0** | Audit each edge TTS checkpoint card: `NeuTTS Air`, `Kokoro-82M`, and accepted `Pocket-TTS` offer clean commercial paths |
| **L23** | `Plachtaa/seed-vc` (`2411.09943`) | **`GPL-3.0`** | **Strong copyleft (`strong_copyleft`)**: linking or bundling forces full derivative source release under GPL-3.0 | Never embed inside proprietary closed binaries; isolated under the `strong_copyleft` refusal tier |
| **L24** | `XTTS-v2` / `VoiceCraft` / `AudioSkills-XL` / Split Taint | CPML / OneWay NC | **Non-commercial model & sub-split bleed**: `XTTS-v2` and `VoiceCraft` weights use **Coqui Public Model License (CPML, NC)**; `AudioSkills-XL` is **NVIDIA OneWay NC**; unfiltered `Emilia`, `CC-BY-SA` `People's Speech`, and noisy `LibriMix` (WHAM! NC) cause split contagion | Enforce automated license manifests in data pipelines to strip CPML, OneWay NC, SA, and noisy WHAM! splits |
| **L25** | `Google HeAR` / `BirdNET 3.0+` / `NatureLM-audio` / `Audio2Face-3D-SDK` | Clinical / Conservation / Custom | **Vertical domain clauses**: `HeAR` binds gated **HAI-DEF** clinical terms; `BirdNET 3.0+` moved to **Apache-2.0 + AUP** (legacy 2.4 was CC-BY-NC-SA-4.0); `NatureLM-audio` is **CC-BY-NC-SA-4.0 + Llama-3.1**; `Audio2Face-3D-SDK` carries NVIDIA Open Model License emotion-recognition clauses | Follow medical-device regulation for clinical models; upgrade to BirdNET 3.0+ for commercial bioacoustics; verify avatar emotion-recognition laws |

### 3.4 Eighteen Verified Canonical Upstream Repository Migrations

Use the verified canonical URLs on the right in all documentation and automation scripts to avoid stale organization names, deprecated clients, or 404 errors:

| Stale Shorthand / Old Path | Verified Canonical URL (in `SOURCES.lock.json`) | Migration & Verification Notes |
| :--- | :--- | :--- |
| `mistralai/mistral-inference` | `https://github.com/mistralai/mistral-common` (with `vLLM`) | Legacy client deprecated; Voxtral serving migrated to `mistral-common` + `vLLM` |
| `facebookresearch/fairseq` | `https://github.com/facebookresearch/fairseq2` | Legacy archived; modern audio/Seamless pipelines live in `fairseq2` |
| `Tencent/Freeze-Omni` | `https://github.com/VITA-MLLM/Freeze-Omni` | Officially hosted under `VITA-MLLM` |
| `NVIDIA/AudioFlamingo` | `https://github.com/NVIDIA/audio-flamingo` | Canonical repo name is lowercase hyphenated |
| `ntu-spml/Full-Duplex-Bench` | `https://github.com/DanielLin94144/Full-Duplex-Bench` | Code in first-author repo; HF dataset under `ntu-spml` |
| `VoiceBench` | `https://github.com/MatthewCYM/VoiceBench` | Official evaluation code repository |
| `VoxServe` | `https://github.com/vox-serve/vox-serve` | Both org and repo are `vox-serve` |
| `volcengine/verl` | `https://github.com/verl-project/verl` & `verl-project/verl-omni` | Migrated to `verl-project`; audio/omni RL lives in `verl-omni` |
| `THUDM/GLM-4-Voice` | `https://github.com/zai-org/GLM-4-Voice` | Zhipu organization migrated to `zai-org` |
| `livekit/turn-detector` | `https://huggingface.co/livekit/turn-detector` | Weights on HF; plugin code bundled in `livekit/agents` |
| `OpenBMB/MiniCPM-o` | `https://github.com/OpenBMB/MiniCPM-V` (plus `OpenBMB/MiniCPM-o-Demo`) | Mainline docs merged under `MiniCPM-V`; weights `openbmb/MiniCPM-o-4_5` |
| `HKUSTAudio/xcodec2` | `https://github.com/zhenye234/X-Codec-2.0` (HF `HKUSTAudio/xcodec2`) | Training source and HF org Hub hosted separately |
| `OpenBMB/llama.cpp-omni` | `https://github.com/OpenBMB/llama.cpp-omni` (upstream `tc-mb/llama.cpp-omni`) | Official org mirror tracking core maintainer repo |
| `Aria-K-Y/BigCodec` | `https://github.com/Aria-K-Alethia/BigCodec` | Verified canonical author GitHub handle |
| `microsoft/Phi-4-multimodal` | `https://huggingface.co/microsoft/Phi-4-multimodal-instruct` | Native HF Hub and `transformers` release; no standalone GitHub repo |
| `MMAR` / `EmoBox` | `https://github.com/ddlBoJack/MMAR` / `https://github.com/emo-box/EmoBox` | Verified directly from primary source (Apache-2.0 / MIT) |
| `MiniXC/TTSDS` | `https://github.com/ttsds/ttsds` | Canonical GitHub repository migrated to `ttsds` org |
| `chenju2k/wavmark` | `https://github.com/wavmark/wavmark` | Canonical GitHub repository migrated to `wavmark` org |

---

## 4. Forensic Citation Errata & Permanent CI Denylist Ledger (`[B-Official Docs & Paper]`)

On `2026-12-08`, all 901 unique arXiv identifiers across the repository and audit reports were live-verified against official `arxiv.org/abs` records. The tables below list only **verified canonical citations**.

All 21 denylisted IDs and 6 retired/phantom acronyms are quarantined inside the fenced JSON block in §4.3 so [`scripts/quality_check.py`](../../../../scripts/quality_check.py) and [`scripts/style_lint.py`](../../../../scripts/style_lint.py) enforce zero prose leakage.

### 4.1 High-Confusion arXiv IDs, Mis-Mapped Papers & Canonical Benchmark Names

| Target | Verified Canonical Citation / Name | Common Confusion, Mis-Mapping & Safeguards |
| :--- | :--- | :--- |
| **The People's Speech** | **`arXiv:2111.09344`** (Galvez et al., NeurIPS 2021 D&B) | Last two digits are `44` (not a same-day image compression preprint); license is `CC-BY-4.0 / CC-BY-SA-4.0`, not CC0 |
| **ParaPairAudioBench** | **`arXiv:2606.24648`** (Jeon et al., NAVER Cloud) | Last five digits are `24648`; do not confuse with a same-month supramolecular chemistry benchmark |
| **CoVoST 2** | **`arXiv:2007.10310`** (Wang, Wu, & Pino) | Canonical ID is `2007.10310`; sibling `2010.05171` by the same group is *fairseq S2T* |
| **Dynamic-SUPERB v1 / P2** | v1 **`arXiv:2309.09510`**; Phase-2 **`arXiv:2411.05361`** | Last five digits of v1 are `09510`; distinct from a same-day Beyond-5G networking preprint |
| **VoxConverse** | **`arXiv:2007.01216`** (Chung et al., Oxford) | Canonical ID is `2007.01216`; real speech paper `2005.08072` belongs to UCSD (Mao, Li, McAuley), not VoxConverse |
| **MTG-Jamendo** | **Bogdanov et al., ICML 2019 ML4MD Workshop / Zenodo** | **No arXiv ID**; do not cite a same-month random-waveguide PDE preprint |
| **NonSpeech7k vs SynParaSpeech** | `NonSpeech7k`: DOI **`10.1049/sil2.12233`** (2023); `SynParaSpeech`: **`arXiv:2509.14946`** | Strictly separate entities: `2509.14946` is a 2025 paralinguistic synthesis paper, never `NonSpeech7k` |
| **NVIDIA Granary** | **`arXiv:2505.13404`** (Koluguri et al., 25 EU langs) | Last five digits are `13404`; distinct from a same-month deep-learning representation preprint |
| **DiariZen** | **`arXiv:2409.09408`** (Han, Landini et al., BUT) | Original paper is `2409.09408`; `2604.21507` is a third-party tutorial overview |
| **EEND / SA-EEND** | **`arXiv:1909.05952`** (SA-EEND **`1909.06247`**, Fujita et al.) | Distinct from a same-month knowledge-base taxonomy preprint |
| **pyannote.audio** | **`arXiv:1911.01255`** (Bredin et al.) | Last five digits are `01255`; distinct from a same-day superconducting-circuit quantum preprint |
| **FlowDec** | **`arXiv:2503.01485`** (Welker, Le, Chen et al., Meta) | Last five digits are `01485`; distinct from a same-day quantum phishing-detection preprint |
| **SafeSpeech** | **`arXiv:2504.09839`** (Zhang et al., USENIX Security 2025) | Year-month prefix is **`2504`**; guard against off-by-one-year typo pointing to an LHC particle-physics paper |
| **Vevo** | **`arXiv:2502.07243`** (Zhang et al., ICLR 2025) | `2501.15442` is *Overview of the Amphion Toolkit (v0.2)*; Vevo proper is `2502.07243` |
| **BLASER 2.0** | **ACL Anthology `2024.findings-emnlp.943`** (Dale & Costa-jussa) | **No arXiv ID**; do not substitute the same group's MT red-teaming preprint |
| **Audible World Models** | **`arXiv:2609.38444`** (Chen et al., GT & Dolby) | Last five digits are `38444`; distinct from a same-month pure-math Borel-graph paper |
| **X2Streaming-ASR** | **`arXiv:2609.08672`** (Lin et al.) | Archived in `2609`; distinct from a following-month smart-racket table-tennis paper |
| **XLS-R + SLS (Deepfake Det.)** | **Zhang, Wen, & Hu, ACM MM 2024 / OpenReview `acJMIXJg2u`** | **No arXiv ID**; do not confuse with a same-month VLM instruction-data preprint |
| **Meta Llama 4 Herd** | **Meta official release blog & model card (2025-04, no valid arXiv)** | A community-cited arXiv ID was administratively removed by arXiv for incorrect authorship; never cite it |
| **SyncLLM / Hibiki / Step-Audio / SELM / YODAS / UniPASE** | `2409.15594` / `2502.03382` (follow-up `2602.11072`) / `2502.11946` / `2312.09747` / `2406.00899` (v3 `2609.29448`) / `2604.14606` | Original six high-confusion CI-gated IDs; verify year-month and final digits to avoid non-audio collisions |
| **Audio Safety, Long-Audio & Tool Families** | Safety: `AudioSafetyBench` (`2604.08867`), `SACRED-Bench` (`2511.10222`), `JALMBench` (`2505.17568`), `AJailBench` (`2505.15406`), `Omni-SafetyBench` (`2508.07173`), `AudioTrust` (`2505.16211`); Long-audio: `BLAB` (`2505.03054`), `AudioMarathon` (`2510.07293`), `VoiceGiraffe` (`2605.27976`); Inst./Tools: `IFEval-Audio` (`2505.16774`), `Speech-IFEval` (`2505.19037`), `VoiceAgentBench` (`2510.07978`), `FDB v3` (`2604.04847`), `τ-Voice` (`2603.13686`), `Audio2Tool` (`2604.22821`) | Always use verified full benchmark names and IDs; retire all 6 phantom/legacy acronyms, and disambiguate `OpenAudio` into `OpenAudio-S1` (TTS model), `OpenAudioBench` (2,701-sample eval), and `OpenAQA-5M` (`2305.10790` training set) |

### 4.2 Key Technical Specifications, Author Attributions & Homonym Disambiguations

| No. | Model / Paper | Verified Ground Truth (Book-Wide Canonical Fact) |
| :-: | :--- | :--- |
| 1 | **`NeuCodec` (`2509.09550`)** | Official title (Julian et al.): *Finite Scalar Quantization Enables Redundant and Transmission-Robust Neural Audio Compression at Low Bit-rates*. Verified `neuphonic/neucodec` FSQ grid is **8D `[4,4,4,4,4,4,4,4]`** ($4^8 = 65{,}536$, 50 Hz / 800 bps), NOT 6D |
| 2 | **`Mimi` Frame Rate & 3 Bitrates** | `encoder_transformer` runs at **25 Hz**, so its 250-frame window spans **`10.0 s`** (not 20 s). Lock codebook count across 6-cb (0.83 kbps), 8-cb (1.10 kbps, Moshi default), and 16-cb (2.20 kbps) comparisons |
| 3 | **`EnCodec` Strides & Causality** | Encoder downsampling strides are **`(2, 4, 5, 8)`** (not reversed); 24 kHz mono is causal streaming, whereas **48 kHz stereo is NON-CAUSAL** |
| 4 | **`Gemma 4` Audio Boundary (`2607.02770`)** | Only **`E2B`, `E4B`, and `12B Unified`** support native audio input; **`26B-A4B` and `31B` are vision+text only** with no native audio encoder |
| 5 | **`VoiceGiraffe` vs `Audio MultiChallenge`** | `VoiceGiraffe` (`2605.27976`) evaluates **extreme long-context audio-language understanding** (113.1 h / 123 recordings / avg 55.2 min / 1,500 QAs); route multi-turn spoken dialogue memory to **`Audio MultiChallenge`** (`2512.14865`) |
| 6 | **`Step-Audio-R1.1` vs `R1.5` (`2604.25719`)** | `R1.1` introduced Dual-Brain Formulation+Articulation streaming; **`R1.5`** is a 32B closed-weight release diagnosing the Verifiable Reward Trap and moving to **Audio RLHF** (77.97 avg) |
| 7 | **`Qwen3.5-Omni` vs `Qwen3-Omni`** | `Qwen3.5-Omni` (`2604.15804`) is a closed-API 3:1 Gated DeltaNet MoE family (256K + ARIA); the open Apache-2.0 `30B-A3B` release is **`Qwen3-Omni`** (`2509.17765`, ~35.3B full bundle) |
| 8 | **`Apple AFM` (`2507.13575`) Scope** | `2507.13575` covers text+vision only (~3B on-device KV-cache sharing + 2-bit QAT; PT-MoE on PCC). Apple's public SpeechLM work lives in `SpeLangy` (`2510.20860`) and `SALAD` (`2510.13632`) |
| 9 | **`ASVspoof 5` Exact Scale** | Verified from `2408.08739` and `2601.03944`: **`32` attack algorithms** and **`53` participating teams** (superseding vague ">20" estimates) |
| 10 | **High-Risk Homonym & Lineage Disambiguations** | **Three CodecFake papers**: CASIA `2405.04880` (Xie et al.) & `2406.08112` (Lu et al.) are distinct from Wu, Tseng, & Lee's **`2406.07237`**. **VRPO origin** is `LLaDA 1.5` (`2505.19223`), adopted by `DIFFA-2` (`2601.23161`). **Flow Map Matching** is `2406.07507`, whereas `2505.18825` is *How to build a consistency model*. **DiffusionGemma** is `2608.00146` (distinct from `2607.13013`). **X-Codec 2.0** community extension `2601.20185` is by solo author H. Zolkepli. **Sound-event hallucination** adds audio paper `2611.25789` alongside vision precursor `LatentLens` (`2602.00462`). **CHiME-8 DASR** overview is `2407.16447` (not single-team `2409.02041`). **Avatar Forcing** splits `2601.00664` (KAIST/NTU) vs `2603.14331` (ZJU/Kling). **SALMONN-omni** cites archival NeurIPS `2505.17060` |
| 11 | **Verified Lead Authors & Exact Titles** | `2409.10358`: **H. Wu & S. Braun** (not Schroter); `2406.07250`/`2506.10097`/`2606.01578` (DCASE Task 2): **T. Nishida** et al.; `2610.34609`: **J. Jeong**; `2403.16865`: **G. Shen**; `2502.03930` (DiTAR): **D. Jia**; `2409.11369` (ELSA): **B. Devnani**; `2601.20094` (T-Mimi): **H. Wu**; `2507.22047` (SAP): **X. Zheng**; `2608.18114`: **M. Zhang & J. Levy**; `2609.26823` (Geng et al.) and `2207.09514` (ESPnet-SE++) use official arXiv titles; `DiagLLM` is *SCIS* DOI `10.1007/s11432-024-4333-7` |
| 12 | **`MiMo-Audio` / `SING` / `SimPOTrans` / Undisclosed** | `MiMo-Audio` (`2512.23808`) tokenizer trains 20 RVQ levels while the 7B LM models the first 8 compressed 4x to 6.25 Hz; `SING` (`2504.08907`) uses a single mono mic + microstructure; `SimPOTrans` (`2610.35042`) is simultaneous-ST RL (not SimPO preference opt.); undisclosed commercial params, double-blind authors, and YouTube link availability are labeled explicitly |

### 4.3 Permanent CI Denylist Gate Reference (21 Denylisted arXiv IDs & 6 Retired/Phantom Acronyms)

`scripts/quality_check.py`, `scripts/quality_check_en.py`, and `scripts/style_lint.py` ban these strings across all prose and Markdown tables, skipping only fenced code blocks (`mask_fenced_code`).

The machine-readable JSON block below documents all **21 denylisted arXiv IDs** and **6 retired/phantom acronyms** strictly for CI auditing; never cite any entry below:

```json
{
  "policy": "PERMANENT_CI_DENYLIST_NEVER_CITE",
  "verified_date": "2026-12-08",
  "denylisted_arxiv_ids_21": [
    {"id": "1906.06735", "actual": "math.AP random waveguides (Garnier)", "use_instead": "MTG-Jamendo: Bogdanov et al., ICML 2019 ML4MD / Zenodo (no arXiv)"},
    {"id": "1909.06249", "actual": "cs.CL KB relations (Parekh et al.)", "use_instead": "EEND: arXiv:1909.05952 / SA-EEND: arXiv:1909.06247"},
    {"id": "1911.01262", "actual": "quant-ph superconducting circuits", "use_instead": "pyannote.audio: arXiv:1911.01255"},
    {"id": "2111.09348", "actual": "eess.IV learned image compression", "use_instead": "The People's Speech: arXiv:2111.09344"},
    {"id": "2309.06824", "actual": "cs.CV ultrasound SAM segmentation", "use_instead": "SELM: arXiv:2312.09747"},
    {"id": "2309.10185", "actual": "cs.NI Beyond-5G QoS orchestration", "use_instead": "Dynamic-SUPERB v1: arXiv:2309.09510"},
    {"id": "2310.17577", "actual": "cs.CV low-light image diffusion", "use_instead": "YODAS v1: arXiv:2406.00899"},
    {"id": "2401.16247", "actual": "cs.CL MT red teaming (Ropers et al.)", "use_instead": "BLASER 2.0: ACL Anthology 2024.findings-emnlp.943 (no arXiv)"},
    {"id": "2404.09839", "actual": "hep-ph LHC open-charm hadrons", "use_instead": "SafeSpeech: arXiv:2504.09839"},
    {"id": "2406.14606", "actual": "hep-th tropical geometry (Salvatori)", "use_instead": "UniPASE: arXiv:2604.14606"},
    {"id": "2409.15258", "actual": "math.CO rainbow saturation numbers", "use_instead": "SyncLLM: arXiv:2409.15594"},
    {"id": "2410.18558", "actual": "cs.CL Infinity-MM VLM data", "use_instead": "XLS-R + SLS: Zhang, Wen, & Hu, ACM MM 2024 / OpenReview acJMIXJg2u"},
    {"id": "2502.03613", "actual": "math.NT supersingular isogeny graph", "use_instead": "Hibiki: arXiv:2502.03382 / Hibiki-Zero: arXiv:2602.11072"},
    {"id": "2502.17515", "actual": "cs.LG user-level private RLHF", "use_instead": "Step-Audio v1: arXiv:2502.11946"},
    {"id": "2503.01799", "actual": "cs.CR PhishVQC phishing URLs", "use_instead": "FlowDec: arXiv:2503.01485"},
    {"id": "2505.11581", "actual": "cs.CV Fractured Entangled Representation", "use_instead": "NVIDIA Granary: arXiv:2505.13404"},
    {"id": "2509.04499", "actual": "cs.CL DeepTRACE citation audit", "use_instead": "Delete fabricated ASR calibration ID"},
    {"id": "2601.11659", "actual": "ADMIN-REMOVED Llama 4 Herd (incorrect authorship)", "use_instead": "Meta official blog & model card (2025-04, no arXiv)"},
    {"id": "2606.13477", "actual": "cs.LG SupraBench supramolecular chemistry", "use_instead": "ParaPairAudioBench: arXiv:2606.24648"},
    {"id": "2609.11919", "actual": "math.LO Borel graph partitions", "use_instead": "Audible World Models: arXiv:2609.38444"},
    {"id": "2610.07823", "actual": "cs.LG TTNet table tennis smart racket", "use_instead": "X2Streaming-ASR: arXiv:2609.08672"}
  ],
  "retired_or_phantom_acronyms_6": [
    {"name": "AudioSafe", "use_instead": "AudioSafetyBench/AudioGuard (2604.08867), SACRED-Bench (2511.10222), JALMBench (2505.17568), AudioTrust (2505.16211)"},
    {"name": "SafetyBench-Audio", "use_instead": "AudioSafetyBench/AudioGuard (2604.08867), AJailBench (2505.15406), Omni-SafetyBench (2508.07173)"},
    {"name": "LongAudioBench", "use_instead": "BLAB (2505.03054), AudioMarathon (2510.07293), VoiceGiraffe (2605.27976)"},
    {"name": "ComplexBench-Audio", "use_instead": "IFEval-Audio (2505.16774), Speech-IFEval (2505.19037)"},
    {"name": "AudioToolBench", "use_instead": "VoiceAgentBench (2510.07978), Full-Duplex-Bench v3 (2604.04847), tau-Voice (2603.13686), Audio2Tool (2604.22821), Real-Time Audio Tool Bench"},
    {"name": "FLEURS-ST", "use_instead": "CoVoST 2 (2007.10310), CVSS (2201.03713), FLEURS (2205.12446) / FLEURS-R (2408.06227)"}
  ]
}
```

---

## Further Navigation

- Evaluation mathematics, four audio red lines, Pareto selection anchors, and decision tree: see Chapter 14 [`14_evaluation-benchmarks-selection.md`](../../../../chapters_en/14_evaluation-benchmarks-selection.md).
- Safety attacks/defenses, partial forgery localization, latent watermarks, and late-2026 regulations: see Chapter 17 [`17_safety-watermarking-privacy.md`](../../../../chapters_en/17_safety-watermarking-privacy.md).
- Machine-readable snapshots and lockfiles: [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json), [`codes/chapters/ch00/SOURCES.lock.json`](../SOURCES.lock.json), and [`codes/chapters/ch00/THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md).
