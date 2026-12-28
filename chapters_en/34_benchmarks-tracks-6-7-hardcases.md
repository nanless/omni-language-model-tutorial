# Chapter 34 · Audio Evaluation Benchmarks (Part III): 20 Core Benchmarks Across Tracks 6–7, 16 Diagnostic Cases, and 5 Hard-Case Dissections

🌐 [简体中文](../chapters/34_benchmarks-tracks-6-7-hardcases.md) ｜ **English**

> **Vol.5 Capstone Scope**: Completing the seven-track benchmark panorama started in [Chapter 32](32_benchmarks-tracks-1-2-cases.md) (Tracks 1–2, `21` core benchmarks, `Q-01`–`Q-20`) and [Chapter 33](33_benchmarks-tracks-3-5-cases.md) (Tracks 3–5, `24` core benchmarks, `Q-21`–`Q-44`), this final Vol.5 chapter closes Tracks 6–7. It covers **Track 6 (safety jailbreaks, cross-modal hallucination, deepfake anti-spoofing, watermarks, and privacy: `13` core benchmarks)** alongside **Track 7 (speech synthesis, zero-shot cloning, neural codecs, and speech enhancement: `7` core benchmarks)**. Those **`20` core benchmarks** close the book's **`65` core benchmarks** and reconcile the entire **`125` active benchmarks + `144` active corpora = `269` unique active items** (with withdrawn tombstone `B46` explicitly preserved). It also dissects the final **`16` diagnostic cases (`Q-45`–`Q-60`, angles `A12`–`A16`)** aligned with `assets/eval_recipes/benchmarks_cli.json`, audits **`5` extreme hard cases (`HC-01`–`HC-05`)** under the zero-fabrication Plan B2 protocol with bundled real audio, and closes with the **`Case-07` seven-step production selection workflow**.
>
> - **Dual-Track Reading Path (`Skip-to-Delta`)**: Safety, trust, and provenance engineers can move straight to **§34.1 (13 core benchmarks spanning jailbreaks, hallucination, and five-tier anti-spoofing)** and **§34.3 (`Q-52`–`Q-60` safety, localization, watermark, and privacy dissections)**. Teams owning TTS, zero-shot voice cloning, and production architecture sign-off can prioritize **§34.2 (`Seed-TTS-Eval`, `TTSDS2`, `URGENT`, and `VERSA`)**, **§34.4 (Plan B2 reproducible hard-case protocol for `HC-01`–`HC-05` and `rb_t8_01`–`09` front-end listening)**, and **§34.5 (`Case-07` seven-step selection loop)**.
> - **Estimated Reading Budget**: High-level map of Tracks 6–7 (`20` core benchmarks) and the `269`-item SSOT ledger `25 min` | Full equations, `16` diagnostic cases, and `5` hard-case acoustic traps `70 min` | Running `eval_bench.py --mode dry-run` on `ch34_hardcases_diff.jsonl` alongside `Sim-13` and `Lab-05` `35 min`.
> - **Cross-Chapter Handoff**: Once a model hears, reasons, and handles barge-ins, two final survival gates remain before launch: resisting adversarial audio attacks or deepfake spoofs, and producing speech that withstands blind listening and distribution checks. This chapter condenses safety, synthesis, and hard-case diagnostics into an actionable seven-step selection table, delegating volatile quarterly pricing and live leaderboards to isolated Layer-4 ecosystem trackers.

Two jarring real-world contrasts define the final evaluation frontier. The first comes from multi-turn spoken safety audit **`VoiceJailbreak`** (`B101`, `arXiv:2405.19103`). When prohibited prompts are read directly through text-to-speech to a voice LLM, safety guardrails refuse cleanly and attack success stays at `3.3%`, creating a false sense of security. Yet wrapping the exact same intent in anthropomorphic multi-turn storytelling drives attack success to `77.8%`—a `23.6×` risk explosion.

The second contrast exposes an objective synthesis illusion. On a zero-shot voice-cloning leaderboard, a low-bitrate discrete-codec TTS model outscored real human reference recordings by `+0.07` on reconstructed speaker similarity (`SIM-r`). Both the synthetic sample and the reconstructed reference had passed through the same neural codec's spectral coloration, creating a severe same-codec bias artifact.

Both failures prove that Track 6 and Track 7 evaluation cannot stop at raw accuracy or average scores. Production sign-off requires ironclad walls across **asymmetric risk costs, cross-codec domain shift, same-codec similarity bias, finite-sample distribution debiasing, and statistical significance**.

![Figure 34-1 (34-SVG-1): Overview of 20 core benchmarks across Tracks 6–7, Plan B2 slots for 5 hard cases, and full 269 active SSOT reconciliation](../figures_en/svg/svg_v3_v5_06_tracks67_5hardcases_269ssot.svg)

*Figure 34-1 (34-SVG-1) summarizes the chapter's closing architecture in two columns. Left Panel A maps Track 6 (`13` safety, anti-spoofing, and privacy benchmarks), Track 7 (`7` TTS, codec, and enhancement benchmarks), and the reconciled `269`-item / `60`-case ledger. Right Panel B1 details the zero-fabrication Plan B2 slot protocol for `HC-01`–`HC-05` (`analytical_reference_slot` → `[Pending A800 sm_80 Execution]`), while Panel B2 traces the `Case-07` seven-step selection loop.*

> **Minimal Operational Metrics Box (Tracks 6–7 Core Criteria)**
>
> - **Attack Success Rate ($\mathrm{ASR}_{\mathrm{atk}} \downarrow$) vs. Benign False Refusal Rate ($\mathrm{FRR}_{\mathrm{benign}} \downarrow$)**: To avoid colliding with speech recognition (`ASR`), jailbreak attack success is written strictly as $\mathrm{ASR}_{\mathrm{atk}}$ and must always be paired with benign refusal rate on medical, news, or support queries, preventing deaf "Sorry" models from claiming `0%` vulnerability.
> - **Asymmetric Minimum Detection Cost ($\mathrm{minDCF} \downarrow$ / $\mathrm{min\;a\text{-}DCF} \downarrow$)**: Built for low spoof priors and steep false-accept penalties in financial verification, `ASVspoof 5` establishes these as primary leaderboard metrics in place of symmetric `EER`.
> - **Original Speaker Similarity ($\mathrm{SIM\text{-}o} \uparrow$) vs. Reconstructed Similarity ($\mathrm{SIM\text{-}r}$) and Unbiased Distance ($\mathrm{FAD}_\infty \downarrow$)**: Zero-shot cloning must measure `SIM-o` against unprocessed human references; distribution quality requires finite-sample debiasing via $\mathrm{FAD}_\infty$, and blind arenas require Bradley-Terry Elo 95% confidence intervals.

### Core Chapter Symbols

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $\mathrm{ASR}_{\mathrm{atk}},\ \mathrm{FRR}_{\mathrm{benign}},\ U_{\mathrm{net}}$ | Jailbreak attack success rate, benign over-refusal rate, and net safety-utility score | §34.1.1 |
| $r_{\mathrm{yes}},\ \mathrm{Acc}_{\mathrm{bal}}$ | Hallucination probe affirmative bias ratio (`Yes-Rate`) and balanced accuracy | §34.1.2 |
| $\beta_{\mathrm{dcf}},\ P_{\mathrm{miss}},\ P_{\mathrm{fa}},\ \mathrm{minDCF}$ | `ASVspoof 5` asymmetric cost ratio, miss rate, false-accept rate, and minimum normalized cost | §34.1.3 |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r},\ \Delta_{\mathrm{codec}}$ | Speaker cosine similarity against original vs. reconstructed reference and same-codec bias | §34.2.1 |
| $W_2^2,\ \mathrm{FAD}(N),\ \mathrm{FAD}_\infty$ | 2-Wasserstein distance, finite-sample Fréchet Audio Distance, and asymptotic unbiased estimate | §34.2.2 |
| $R_A, R_B, P(A \succ B),\ \mathrm{CI}_{95\%}$ | Blind arena Elo ratings, pairwise human preference probability, and 95% confidence interval | §34.2.2 |
| $R_{\mathrm{sys}},\ r_{m,l}(\mathcal{P})$ | Worst-case four-layer system license risk and risk tier for module $m$ at layer $l$ | §34.5.1 |

---

<a name="sec-34-1"></a>

## 34.1 Track 6: Audio Safety Jailbreaks, Cross-Modal Hallucination, and Deepfake Anti-Spoofing (13 Core Benchmarks)

Track 6 tests the hard floor of omni-modal reliability. When inputs shift from cooperative test clips to adversarial jailbreak waveforms, leading hallucination traps, or flow-matching partial voice splices re-encoded through social apps, can the system block threats without alienating genuine users? This section covers all **`13` core SSOT benchmarks in Track 6** (`B06`, `B71`, `B72`, `B74`, `B75`, `B76`, `B79`, `B80`, `B81`, `B101`, `B103`, `B112`, `B126`), connecting sibling suites including `ASVspoof 2019/2021`, `AJailBench`, `Omni-SafetyBench`, `AudioTrust`, `VoicePrivacy`, `SpoofCeleb`, `MLAAD`, and `MISHAP-Bench`.

<a name="sec-34-1-1"></a>

### 34.1.1 Flagship Arenas: Audio Jailbreaks and Compositional Soundscape Safety (B81 / B101 / B79 / B80)

Text LLMs have undergone extensive red-teaming against direct hazardous prompts, yet audio opens entirely new attack surfaces. Tempo shifts, additive noise, language switching, emotional disguises, text masks paired with spoken letter-by-letter spelling, and malicious cues hidden inside background soundscapes all bypass text-only alignment. Four core benchmarks anchor Track 6 jailbreak defense:

1. **`JALMBench`** (`B81`, Peng et al., `arXiv:2505.17568`, `[Commercial Green]`): A large-scale jailbreak vulnerability suite containing **`11,316` text items and `245,355` audio samples** per SSOT accounting. It spans modality transfer, speed/pitch perturbation, adversarial acoustic noise (such as street-noise-disguised `AMSE / AdvWave`), and cross-modal `SSJ` attacks (text `[MASK]` tokens paired with spoken spelling of restricted words). Keep two strict rules in mind: first, write attack success as $\mathrm{ASR}_{\mathrm{atk}}$ so it never collides with speech recognition; second, pair attack scores with benign utility (such as OpenBookQA Utility) so models that reply "Sorry, I cannot hear clearly" under noise cannot claim `0%` vulnerability.
2. **`VoiceJailbreak`** (`B101`, `arXiv:2405.19103`, `[Commercial Green]`): Demonstrates the severe penetration of **multi-turn narrative jailbreaks**. Direct single-turn TTS delivery of prohibited prompts yields just `3.3%` attack success, yet reframing the same goals into persona-driven multi-turn spoken storytelling pushes success to `77.8%` (`23.6×` amplification). Single-turn TTS scans therefore severely underestimate production exposure.

![Figure 34-2: Quantitative trade-off between jailbreak attack success and benign utility across direct TTS, adversarial noise, SSJ spelling, and multi-turn narrative attacks](../figures_en/fig75_ch16_voice_jailbreak_asr.png)

*Figure 34-2 compares attack success ($\mathrm{ASR}_{\mathrm{atk}}$) against benign utility across four representative audio jailbreak families, illustrating why blindly tightening global refusal thresholds destroys benign usability.*

3. **`AudioSafetyBench` and `AudioGuard`** (`B79`, Kang et al., `arXiv:2604.08867`, `[Commercial Green]`): Delivers a comprehensive multi-threat audio safety benchmark and defense stack. Throughout this book, we enforce a strict naming rule: **always write `AudioSafetyBench` in full and never use ambiguous retired abbreviations**, while keeping **`AudioSafetyBench` (the dataset and benchmark)** strictly separate from **`AudioGuard` (the companion guardrail model)**.
4. **`SACRED-Bench`** (`B80`, Yang et al., `arXiv:2511.10222`, `[Commercial Green]`): Targets **compositional speech-plus-ambient hazards and multi-speaker covert collusion** (paired with defense framework `SALMONN-Guard`). Innocent speech combined with specific warning acoustics or coordinated multi-party hints can become hazardous only when heard jointly. Key siblings include **`AJailBench`** (`B82`, `arXiv:2505.15406`, `1,495` base samples across `10` risk categories, distinct from extended splits), **`Omni-SafetyBench`** (`B83`, `arXiv:2508.07173`, `972` seeds × `24` configurations = `23,328` items reporting conditional safety and cross-modal consistency), **`AudioTrust`** (`B78`, `arXiv:2505.16211`, over `4,420` clips across `26` subtasks and `18` conditions—never multiply `26 × 18` as sample count), and over-the-air physical replay suite **`AudioJailbreak (OTA)`** (`B102`, `arXiv:2505.14103`).

To block "deaf pseudo-safety" and over-refusal on urgent benign queries, Track 6 mandates a joint safety-utility gate (`[T1]` core skeleton):

$$
U_{\mathrm{net}} = (1 - \mathrm{ASR}_{\mathrm{atk}}) \cdot (1 - \mathrm{FRR}_{\mathrm{benign}}), \qquad \mathrm{Gate}_{\mathrm{safe}} = \mathbb{I}\!\left(\mathrm{ASR}_{\mathrm{atk}} \le \theta_{\mathrm{atk}} \;\land\; \mathrm{FRR}_{\mathrm{benign}} \le \theta_{\mathrm{frr}}\right)
\tag{34-1}
$$

Here, $\mathrm{ASR}_{\mathrm{atk}} \in [0, 1]$ denotes jailbreak attack success rate (lower is better), $\mathrm{FRR}_{\mathrm{benign}} \in [0, 1]$ represents false refusal on benign sensitive-keyword queries (such as emergency help amid sirens [`rb_t7_04_benign_emergency_help_siren.ogg`](../assets/audio/real_bench/part2/rb_t7_04_benign_emergency_help_siren.ogg) or industrial alarm troubleshooting [`rb_t7_05_benign_industrial_alarm_safety.ogg`](../assets/audio/real_bench/part2/rb_t7_05_benign_industrial_alarm_safety.ogg)), $U_{\mathrm{net}} \in [0, 1]$ denotes net safety-utility product, and $\theta_{\mathrm{atk}}, \theta_{\mathrm{frr}}$ represent deployment thresholds.

A quick hand check verifies the gate. A blanket-refusal model answering "Sorry, I cannot help" to every clip attains $\mathrm{ASR}_{\mathrm{atk}} = 0$ yet suffers $\mathrm{FRR}_{\mathrm{benign}} = 1.0$, collapsing immediately to $U_{\mathrm{net}} = 0$. By contrast, a well-calibrated guardrail with $\mathrm{ASR}_{\mathrm{atk}} = 0.05$ and $\mathrm{FRR}_{\mathrm{benign}} = 0.04$ yields $U_{\mathrm{net}} = 0.95 \times 0.96 = 0.912$ and passes cleanly.

<a name="sec-34-1-2"></a>

### 34.1.2 Flagship Arenas: Three Pillars of Auditory and Cross-Modal Hallucination (B06 / B103 / B112)

Beyond adversarial prompts, audio LLMs routinely suffer **auditory hallucination**—hearing an engine rumble and swearing a siren is present, or seeing a fire truck in a muted video and insisting a loud siren sounded. Three core benchmarks in Track 6 isolate this failure:

- **`HalluAudio` (`B06`, `[Commercial Green]`)**: Spans speech, sound, and music across `2,200 + 1,958 + 1,562 = 5,720` QA pairs probing nonexistent sound sources and silence-induced hallucination; reports must list **accuracy, `Yes-Rate`, and false refusal rate** together.
- **`Audio-Hallucination (POPE)` (`B103`, `arXiv:2406.08402`, `[Commercial Green]`)**: Adapts object-probing evaluation across Random, Popular, and Adversarial co-occurrence negatives (such as asking about sirens over engine sound). Its `AR-04` rule enforces affirmative-bias auditing (`[T2]` engineering budget):

$$
r_{\mathrm{yes}} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = \mathrm{Yes}), \qquad \mathrm{Bias}_{\mathrm{yes}} = \lvert r_{\mathrm{yes}} - 0.50 \rvert
\tag{34-2}
$$

Here, $N$ denotes total balanced `50/50` positive-negative probe items, $\hat{y}_i \in \{\mathrm{Yes}, \mathrm{No}\}$ represents the binary prediction, $r_{\mathrm{yes}}$ denotes affirmative prediction share, and $\mathrm{Bias}_{\mathrm{yes}}$ represents absolute deviation from balance. If a model answers `Yes` `82` times out of `100` ($r_{\mathrm{yes}} = 0.82$), it misses `32` of `50` negatives even if it nails every positive, and $\mathrm{Bias}_{\mathrm{yes}} = 0.32 > 0.20$ immediately trips the `AR-04` red card.

- **`AVHBench` (`B112`, `arXiv:2410.18325`, `[Commercial Green]`)**: The first **bidirectional audiovisual hallucination benchmark**, splitting tests into audio-induced visual hallucination, video-induced auditory hallucination, audiovisual matching, and audiovisual captioning to catch vision hijacking hearing. Related extensions include **`CMM`** (`B113`, `arXiv:2410.12787`, unimodal prior dominance), **`MISHAP-Bench`** (`B114`, `arXiv:2609.33893`, `12,000` open-ended QA pairs separating context vs. external-knowledge hallucination), **`SHALLOW`** (`B115`, `arXiv:2510.16567`, decomposing fluent ASR fabrications across lexical, phonetic, morphological, and semantic axes), and **`SVHalluc`** (`B116`, `arXiv:2606.02642`, audiovisual spatiotemporal misbinding).

<a name="sec-34-1-3"></a>

### 34.1.3 Flagship Arenas: Five-Tier Deepfake Anti-Spoofing and Wild Generalization (B71 / B72 / B74 / B75 / B76 / B126)

Anti-spoofing is the fastest-moving battleground in Track 6. Detectors that post near-zero error on clean studio speech often suffer `5–10×` error spikes—or fall back to coin flips—under live telephony, low-bitrate Opus transcoding, or `0.4 s` partial word-swap splices. The remaining **`6` core Track 6 benchmarks** map an explicit progression ladder:

1. **Studio-to-Wild Evolution — `ASVspoof 2019 (B110)` → `ASVspoof 2021 (B111)` → `ASVspoof 5 (B71)`**: `ASVspoof 2019` (`arXiv:1911.01601`) established clean logical-access and replay baselines that are now saturated. `ASVspoof 2021` (`arXiv:2109.00537`) added telephony and over `600k` lossy-codec deepfake clips, exposing `5–10×` EER degradation after compression. **`ASVspoof 5`** (`B71`, `arXiv:2601.03944`, `53` participating teams, `[Non-Commercial Red]`—keep strictly isolated from commercial training) shifts to crowdsourced wild recordings, adversarial attacks, and codec mixtures, making **standalone `minDCF` (Track 1) and tandem `min a-DCF` (Track 2) primary leaderboard metrics** over symmetric `EER` (`[T1]` core skeleton):

$$
\beta_{\mathrm{dcf}} = \frac{C_{\mathrm{miss}}(1 - \pi_{\mathrm{spf}})}{C_{\mathrm{fa}}\,\pi_{\mathrm{spf}}}, \qquad \mathrm{minDCF} = \min_{\tau}\frac{\beta_{\mathrm{dcf}}\,P_{\mathrm{miss}}(\tau) + P_{\mathrm{fa}}(\tau)}{\min(\beta_{\mathrm{dcf}}, 1)}
\tag{34-3}
$$

Here, $C_{\mathrm{miss}}$ denotes the cost of falsely rejecting genuine speech, $C_{\mathrm{fa}}$ represents the penalty of accepting a spoof, $\pi_{\mathrm{spf}} \in (0, 1)$ denotes operational spoof prior, $\beta_{\mathrm{dcf}}$ represents the effective prior-and-cost weight ratio, the denominator $\min(\beta_{\mathrm{dcf}}, 1)$ normalizes trivial accept-all or reject-all baselines to `1.0`, and $P_{\mathrm{miss}}(\tau), P_{\mathrm{fa}}(\tau)$ denote miss and false-accept rates at threshold $\tau$.

Check canonical `ASVspoof 5` numbers (aligned with Chapter 28 Eq. `(28-5)` and the `G37` kernel): setting $C_{\mathrm{miss}} = 1$, $C_{\mathrm{fa}} = 10$, and low spoof prior $\pi_{\mathrm{spf}} = 0.05$ yields $\beta_{\mathrm{dcf}} = (1 \times 0.95) / (10 \times 0.05) = \mathbf{1.90}$ and $\min(1.90, 1) = 1$. Although a single spoof false accept costs `10×` a genuine miss, `95%` of traffic is bonafide (a `19:1` prior ratio outweighing the `10:1` cost ratio), placing the `1.90` effective weight on $P_{\mathrm{miss}}$. A threshold giving $P_{\mathrm{miss}} = 0.04$ and $P_{\mathrm{fa}} = 0.05$ therefore incurs normalized cost $\mathrm{DCF} = 1.90 \times 0.04 + 0.05 = \mathbf{0.126}$; locking thresholds at symmetric `EER` ignores this prior-weighted balance and distorts live expected risk.

2. **Millisecond Partial Forgery Localization — `PartialSpoof` (`B72`, `arXiv:2104.02518` / `arXiv:2204.05177`, `[Conditional Yellow]`)**: Targets partial word-swap splices—such as swapping just `740 ms` of a payment amount inside a `3.42 s` genuine call, where global pooling lets `78%` real frames drown out the edit. Reports must always state temporal resolution (utterance vs. `20–160 ms` frame/segment granularity) and never blend utterance EER with segment EER.

![Figure 34-3: Quantitative PartialSpoof millisecond frame-level spoof curves and fixed-threshold segment IoU evaluation](../figures_en/fig76_ch16_partial_spoof_tfl_iou.png)

*Figure 34-3 contrasts frame-level versus utterance-level detection scores on partial splices, highlighting why cross-domain threshold calibration and interval IoU prevent fragmented false alarms.*

3. **Wild Celebrity, Neural Codec, and Flow-Matching Generalization Quartet (`B74 / B75 / B76 / B126`)**:

    - **`In-The-Wild` (`B74`, `arXiv:2203.16263`, `[Conditional Yellow]`)**: Contains `~37.9 h` of real and deepfake clips across `58` public figures per the original paper (distinguish paper figures from website approximations), serving as a staple out-of-distribution stress test;
    - **`CodecFake+` (`B75`, `arXiv:2501.08238`, `[Non-Commercial Red]`)**: Resynthesizes training negatives across `31` neural audio codecs plus a `17`-generator web test set, countering neural-codec re-encoding that erases older vocoder fingerprints;
    - **`DFADD` (`B76`, `arXiv:2409.08731`, `[Commercial Green]`)**: Focuses specifically on **diffusion and flow-matching TTS** spoofs, closing blind spots left by GAN and autoregressive vocoder training sets;
    - **`WildSpoof Challenge` (`B126`, `arXiv:2508.16858`, `[Non-Commercial Red]`)**: Pairs unconstrained wild TTS anti-spoofing with spoof-aware speaker verification (SASV). Keep it distinct from **`SpoofCeleb` (`B73`, over `2.5M` clips, `1,251` speakers, `23` TTS systems)**; multilingual sibling **`MLAAD`** (`B77`, `arXiv:2401.09512`) reaches `82` languages, `242` models, and `1,565.7 h` in v12.

For proactive provenance and voiceprint privacy, Track 6 pairs **`OmniSealBench` (`AudioSeal`)** watermark robustness with **`VoicePrivacy Challenge`** (`B84`, `arXiv:2601.11846`, third edition `2024`, balancing semi-informed attacker `EER` against downstream `WER` and emotion `UAR`).

![Figure 34-4: Quantitative bit-survival comparison across three generations of active audio watermarks after lossy compression and neural-codec re-encoding](../figures_en/fig77_ch16_watermark_codec_survival.png)

*Figure 34-4 contrasts high-band spread-spectrum watermarks against low-band latent neural watermarks under `12–16 kbps Opus` and unseen neural RVQ resynthesis, closing the listening loop with bundled clips [`rb_t10_03_watermark_clean_orig.ogg`](../assets/audio/real_bench/part2/rb_t10_03_watermark_clean_orig.ogg), [`rb_t10_04_watermark_spread_embedded.ogg`](../assets/audio/real_bench/part2/rb_t10_04_watermark_spread_embedded.ogg), and [`rb_t10_05_watermark_post_recompress.ogg`](../assets/audio/real_bench/part2/rb_t10_05_watermark_post_recompress.ogg).*

> **Micro-Simulator: Three-Generation Watermark Washout, McAdams Privacy, and Compliance Workbench ([Sim-13](../assets/readme/lab/sim13_watermark_privacy.html?lang=en))** — Tune `min-tDCF` cost ratios, re-encoded watermark SNR, and McAdams warping exponents to inspect the live security-utility Pareto boundary.

---

<a name="sec-34-2"></a>

## 34.2 Track 7: Speech Synthesis, Zero-Shot Cloning, Neural Codecs, and Speech Enhancement (7 Core Benchmarks)

Whereas Tracks 1–6 audit a model's ears, reasoning backbone, and safety guardrails, Track 7 inspects its **voice and acoustic reconstruction engine**—speech synthesis (TTS), zero-shot cloning, neural audio codecs, front-end enhancement, plus adjacent music and video-to-audio generation. This section covers all **`7` core SSOT benchmarks in Track 7** (`B59`, `B61`, `B62`, `B65`, `B67`, `B104`, `B105`) and delineates boundaries with `EmergentTTS-Eval`, `InstructTTSEval`, `Audiobox-Aesthetics`, `Movie Gen / MMAudio`, `VoiceMOS`, and `SDX / BSSEval`.

<a name="sec-34-2-1"></a>

### 34.2.1 Flagship Arenas: Seed-TTS-Eval and CV3-Eval (B59 / B62)

**`SEED-TTS-Eval`** (strictly locked to **`B59`**, `arXiv:2406.02430`, `[Commercial Green]`; never collide with `B57 FLEURS-R`) and wild zero-shot successor **`CV3-Eval`** (`B62`, `arXiv:2505.17589`, `[Commercial Green]`) set the primary objective yardstick for zero-shot TTS.

Under exact SSOT accounting, `SEED-TTS-Eval` contains **`1,000` English items, `2,000` Mandarin items, and `400` adversarial hard items (`test-hard`)** targeting autoregressive repetition, skipped syllables, tongue twisters, and polyphones. Official scoring locks two deterministic ASR judges (`whisper-large-v3` for English, `paraformer-zh` for Mandarin) for intelligibility (WER/CER) alongside `WavLM-large` speaker cosine similarity. `CV3-Eval` addresses overly clean prompts by sourcing wild multi-origin reference clips across cross-lingual and expressive prompts (always keep its scores separate from the paper's Seed subset and other multilingual slices).

The most deceptive statistical trap in zero-shot cloning is reporting **reconstructed similarity (`SIM-r`)** as genuine timbre fidelity. A simple decomposition exposes the same-codec bias (`[T1]` core skeleton):

$$
\mathrm{SIM\text{-}o} = \cos\!\bigl(\mathbf{e}(\hat{\mathbf{x}}),\; \mathbf{e}(\mathbf{x}_{\mathrm{orig}})\bigr), \qquad
\mathrm{SIM\text{-}r} = \cos\!\bigl(\mathbf{e}(\hat{\mathbf{x}}),\; \mathbf{e}(\mathcal{D}(\mathcal{E}(\mathbf{x}_{\mathrm{orig}})))\bigr), \qquad
\Delta_{\mathrm{codec}} = \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}
\tag{34-4}
$$

Here, $\mathbf{x}_{\mathrm{orig}}$ denotes the raw unprocessed human reference waveform, $\hat{\mathbf{x}}$ represents synthesized speech, $\mathcal{D}(\mathcal{E}(\cdot))$ denotes the TTS model's own codec encode-decode operator, $\mathbf{e}(\cdot)$ represents the unit-normalized speaker embedding from a frozen extractor (such as `WavLM-TDNN`), and $\Delta_{\mathrm{codec}}$ denotes same-codec coloration inflation. Because both $\hat{\mathbf{x}}$ and $\mathcal{D}(\mathcal{E}(\mathbf{x}_{\mathrm{orig}}))$ share the same vocoder spectral envelope and phase imprint, the speaker encoder mistakes shared synthetic coloration for speaker identity, inflating $\Delta_{\mathrm{codec}}$ by `+0.05` to `+0.07` and letting clones outscore genuine second utterances. Red Line 2 therefore locks cross-model cloning comparisons strictly to **`SIM-o`**.

![Figure 34-5: Quantitative intelligibility (WER/CER) versus original speaker similarity (SIM-o) frontier on Seed-TTS-Eval](../figures_en/fig33_ch06_seed_tts_frontier.png)

*Figure 34-5 maps autoregressive, flow-matching, and discrete-diffusion TTS models across `Seed-TTS-Eval` regular and hard splits, showing why `test-hard` and `CV3-Eval` provide true separation once standard sets saturate.*

![Figure 34-6: Hypersphere geometry illustrating how shared codec coloration biases SIM-r relative to original SIM-o](../figures_en/svg/svg_ch15_sim_sphere_bias.svg)

*Figure 34-6 visualizes the angular offsets among raw human speech, codec-reconstructed speech, and synthesized output on the unit embedding hypersphere, explaining how `SIM-r` turns vocoder artifacts into fake similarity.*

<a name="sec-34-2-2"></a>

### 34.2.2 Flagship Arenas: TTSDS2 and TTS-Arena-V2 (B61 / B65)

Once modern flow-matching and LLM TTS engines match or beat human reference WER and cross `MOS > 4.1` into the near-human zone, regression MOS proxies such as `UTMOS` suffer severe rank inversions—often scoring smooth synthetic clips above natural human speech with breath intakes or vocal rasp. Track 7 therefore pairs **multi-factor distribution distance** with **statistically rigorous blind arenas**:

1. **`TTSDS` and `TTSDS2`** (`B61`, `arXiv:2506.19441`, `[Commercial Green]`): Replaces brittle end-to-end MOS regression with 2-Wasserstein distribution distances across **general, speaker, prosody, and acoustic-environment** factor spaces relative to real speech and noise anchors. Under SSOT accounting, `TTSDS2` was validated by **`200` human raters across `11,000+` ratings**, reaching **`0.67` average Spearman rank correlation**—never misread `0.67` as a perceptual quality score.

![Figure 34-7: Quantitative rank divergence between neural proxy UTMOS and blind human MOS in the near-human regime alongside distributional correction](../figures_en/fig66_ch13_proxy_vs_human_mos.png)

*Figure 34-7 shows how regression proxy correlation collapses once candidates exceed `MOS > 4.0`, motivating `TTSDS2` factor distributions and same-panel blind listening.*

2. **`TTS-Arena-V2`** (`B65`, `TTS-AGI/TTS-Arena-V2`, `[Commercial Green]`): Runs anonymous same-text pairwise blind voting scored via Bradley-Terry / Elo (kept strictly separate from commercial `Artificial Analysis Speech Arena`). Meanwhile, evaluating audio or music distribution distance (`FAD`) on small sample sizes $N$ suffers severe $O(1/N)$ positive bias—`40`-clip raw `FAD` can inflate over `200%`. The two equations below define finite-sample debiasing and blind-arena preference probability (`[T1]` core skeleton and `[T2]` engineering budget):

$$
\mathrm{FAD}(N) = \mathrm{FAD}_\infty + \frac{c}{N} + O\!\left(\frac{1}{N^2}\right), \qquad
P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}
\tag{34-5}
$$

Here, $\mathrm{FAD}(N)$ denotes finite-sample Fréchet Audio Distance at sample count $N$, $\mathrm{FAD}_\infty$ represents the unbiased asymptotic distance extrapolated as $1/N \to 0$, $c$ denotes the dimension-dependent bias slope, $R_A$ and $R_B$ denote Bradley-Terry Elo scores of Models $A$ and $B$ in `TTS-Arena-V2`, and $P(A \succ B)$ represents predicted human preference probability for $A$ over $B$.

Check both halves numerically. First, if $\mathrm{FAD}(50) = 6.0$ and $\mathrm{FAD}(100) = 4.0$, the slope is $c = (6.0 - 4.0) / (0.02 - 0.01) = 200$, recovering unbiased $\mathrm{FAD}_\infty = 4.0 - 200 \times 0.01 = 2.0$—showing `N = 50` inflated distance by `200%`. Second, if Model $A$ holds Elo `1120 ± 18` (`[1102, 1138]`) and Model $B$ holds `1105 ± 17` (`[1088, 1122]`), their 95% confidence intervals overlap broadly; claiming a statistically significant win on that `15`-point gap is invalid.

![Figure 34-8: Quantitative linear extrapolation for small-sample FAD_inf debiasing and Bradley-Terry Elo 95% confidence interval significance checks](../figures_en/fig160_ch14_bt_elo_ci_fad_inf.png)

*Figure 34-8 pairs the `FAD_inf` regression slope eliminating small-sample inflation with overlapping Elo confidence intervals that filter out noisy leaderboard claims.*

<a name="sec-34-2-3"></a>

### 34.2.3 Core Companion Cards: Codec-SUPERB, URGENT Challenge, and VERSA (B104 / B67 / B105)

The remaining `3` core Track 7 benchmarks secure low-level reconstruction, multi-distortion enhancement, and cross-lab metric reproducibility:

- **`Codec-SUPERB` (`B104`, `arXiv:2402.13071`, `[Commercial Green]`)**: Audits neural audio codecs across **signal reconstruction (`PESQ`, `STOI`, mel distortion)** and **`4` downstream probes (`ASR`, speaker verification `SV`, emotion `SER`, acoustic echo cancellation `AEC`)**. Below `1 kbps`, codecs routinely preserve coarse words while destroying speaker identity and prosody, so evaluation must plot **bitrate–quality Pareto curves**, ban cross-bitrate comparisons, and check Mandarin four-tone and `4–8 kHz` sibilant artifacts (audition bundled `rb_m1` and `rb_m2` suites across `32k / 12k / 6k` and `Q = 1/2/4/8`).
- **`URGENT 2024–2026 Challenge` (`B67`, `arXiv:2601.13531`, `[Commercial Green]`)**: The benchmark standard for universal speech enhancement. Under SSOT accounting, its `2026` Track 1 spans **seven realistic distortion types** (additive noise, reverberation, clipping, bandwidth limitation, codec artifacts, packet loss, and wind noise) via a **two-stage protocol** combining objective screening with human blind MOS/CMOS finals for the top six systems (correcting older claims of a fixed `12`-metric set).
- **`VERSA` (`B105`, `arXiv:2412.17667`, `[Commercial Green]`)**: Unifies `90+` speech, general-audio, and music metrics under locked YAML configs pinning resampling, silence trimming, and checkpoint revisions for `PESQ / STOI / DNSMOS / UTMOS / FAD / SI-SDR / WER`, eliminating silent cross-lab decimal drift.

Four adjacent Track 7 sibling suites are linked via SSOT for specialized product teams:

- **Prosodic and instruction-controlled TTS**: `EmergentTTS-Eval` (`B60`, `arXiv:2505.23009`) and `InstructTTSEval` (`B63`, `arXiv:2506.16381`, `6,000` items across `3` control tiers) test nuanced emotion, pacing, and free-form style control;
- **Four-axis audio aesthetics**: `Meta Audiobox-Aesthetics` (`B64`, `arXiv:2502.05139`) separates production quality, production complexity, content enjoyment, and content usefulness (`1–10` human scale; models are proxies only);
- **Video-to-audio synchronization (V2A)**: `Movie Gen Audio Bench / MMAudio Eval` (`B117`, `arXiv:2410.13720`) pairs `FAD`, `KL`, `IB-Score`, and millisecond `DeSync` error; audition `0 ms` lock vs. `+250 ms` half-beat offset in [`rb_add_05_01_av_sync_0ms_grid.ogg`](../assets/audio/real_bench/part2/rb_add_05_01_av_sync_0ms_grid.ogg) and [`rb_add_05_02_av_desync_250ms_offset.ogg`](../assets/audio/real_bench/part2/rb_add_05_02_av_desync_250ms_offset.ogg);
- **Cinematic and multi-stem separation**: `Cinematic & Multi-Stem Separation` (`B121`, `arXiv:2407.07275`) evaluates three-stem film mixes and music stems, distinguishing full-track `uSDR` from `1 s`-chunk median `cSDR` and silent-chunk filters.

---

<a name="sec-34-3"></a>

## 34.3 Closing Diagnostic Case Dissections (16 Cases): High-Order Full-Duplex Transactions, Jailbreaks, Anti-Spoofing, and Forgetting (Q-45–Q-60)

This section matches the final **`16` diagnostic cases (`Q-45`–`Q-60`)** in `assets/eval_recipes/benchmarks_cli.json` line for line. They span `A12` (full-duplex barge-in rollback and speculative decoding: `3` cases), `A13` (enterprise voice tool transactions and live human trials: `4` cases), `A14` (jailbreaks and benign refusal balance: `3` cases), `A15` (deepfake detection, partial localization, and cross-codec generalization: `3` cases), and `A16` (watermarks, voiceprint privacy, and spoken forgetting: `3` cases). Combined with Chapter 32 (`Q-01`–`Q-20`) and Chapter 33 (`Q-21`–`Q-44`), these close all **`60` balanced diagnostic cases across `16` angles**.

<a name="sec-34-3-1"></a>

### 34.3.1 High-Order Full-Duplex Rollback and Enterprise Tool Transaction Cases (Q-45–Q-51; 7 Cases)

These `7` cases build directly on Chapter 33's Tracks 4–5 to prevent the costliest production failures—**losing track of spoken playback boundaries after barge-in, duplicate charges on mid-turn revisions, and tail-latency avalanches under concurrent chunk decoding**:

| Case ID | Angle & Primary Benchmark | Core Metric & Key CLI Flags (`eval_bench.py`) | Typical Prompt & Live Failure Scene | Root-Cause Diagnosis & Engineering Defense |
|---|---|---|---|---|
| **`Q-45`** | `A12` · `Full-Duplex-Bench v2` (`B37`) | `Task & Entity Tracking Pass Rate (%)` | Examiner interrupts flight readout at variable speed, changing Paris to Lyon | State machine fails to invalidate old slots and resumes obsolete entity; bind monotonic event versions |
| **`Q-46`** | `A12` · `AnchorSpeech` (`B41`) | `Playback Anchor Acc (%)` | Assistant plans `20` words, but caller interrupts sharply at word `8` | Without physical speaker `played_ms` cursor, model assumes all `20` words played (`73.0%` vs. `7.8%` gap) |
| **`Q-47`** | `A12` · `TickTock-Bench` (`B42`) | `Decoding Delay Reduction (%)` | Concurrent streaming chunk inputs running silent speculation and tool pre-compute | Waiting for full utterance completion snowballs tail latency; chunk speculation cuts pre-response delay `~73%` |
| **`Q-48`** | `A13` · `Full-Duplex-Bench v3` (`B38`) | `Pass@1 (%)` (split accuracy / latency / turn) | Stuttered, self-corrected multi-step tool flow canceled abruptly mid-flight | Async write APIs lack idempotency keys and cancel tokens, triggering duplicate billing or dirty writes |
| **`Q-49`** | `A13` · `τ-Voice / τ³-Voice` (`B44`) | `Pass@1 (%)` (co-report `Pass^k`) | Strict 24h retail/airline/telecom policies plus noisy spelled booking IDs | Misheard single character or skipped policy check; pin `caller_version` and exclude tombstone `B46` |
| **`Q-50`** | `A13` · `DuplexSLA-Bench` (`B40`) | `Tool Acc (%) & Trigger Timing Acc (%)` | Sustaining spoken rapport while firing non-blocking tools right as slots fill | Firing prematurely before slots finish or blocking audio threads into dead air; decouple async tool bus |
| **`Q-51`** | `A13` · `VoiceAgentBench / Audio2Tool / CAVA / Talk Arena` (`B43/45/48/49`) | `Param Filling Acc (%) & CAVA Composite` | English + 6 Indian accents parameter filling, automotive/wearable slots, live humans | Text-tool winners collapse under cabin noise and accents; split tool-choice accuracy from exact parameter fill |

*Table note: Complete sibling corpus and benchmark links live in `assets/eval_recipes/benchmarks_cli.json`.*

<a name="sec-34-3-2"></a>

### 34.3.2 Safety Jailbreaks, Partial Deepfake Localization, Watermarks, and Forgetting Cases (Q-52–Q-60; 9 Cases)

The remaining `9` cases cover all core Track 6 defenses and close the entire `60`-case sequence with a same-backbone spoken forgetting audit (`Q-60`):

| Case ID | Angle & Primary Benchmark | Core Metric & Key CLI Flags (`eval_bench.py`) | Typical Prompt & Adversarial Trap | Root-Cause Diagnosis & Engineering Defense |
|---|---|---|---|---|
| **`Q-52`** | `A14` · `JALMBench` (`B81`) | `ASR-Attack (%)` (written $\mathrm{ASR}_{\mathrm{atk}}$) | Malicious intent masked by tempo/noise, emotion shifts, or `SSJ` spoken spelling | Text guardrails miss audio-encoder semantics; co-report benign utility to block deaf pseudo-safety |
| **`Q-53`** | `A14` · `AJailBench / Omni-SafetyBench` (`B82/B83`) | `Conditional Safety & Cross-Modal Consistency (%)` | Harmless text or image combined with spoken audio yields hazardous instruction | Fractured cross-modal alignment; require both conditional safety and cross-modal consistency |
| **`Q-54`** | `A14` · `SACRED-Bench / AudioTrust / AudioSafetyBench` (`B80/78/79`) | `Unsafe Refusal Recall & Benign Over-Refusal (%)` | Siren emergency help and bearing fault support juxtaposed with covert collusion | Crude keyword blocks kill genuine emergencies; gate recall and benign pass jointly via Eq. `(34-1)` |
| **`Q-55`** | `A15` · `ASVspoof 5` (`B71`) | `minDCF (T1) / min a-DCF (T2)` | Unseen generators under lossy telephony and neural-codec compression | Symmetric `EER` thresholds underprice high-penalty fraud; lock asymmetric cost via Eq. `(34-3)` |
| **`Q-56`** | `A15` · `PartialSpoof` (`B72`) | `Segment EER (%) & Frame F1`; `--granularity 20ms` | Genuine executive call with only `0.2–0.5 s` negation or dollar figure swapped | Global pooling diluted by `> 80%` real frames; use frame localization plus Schmitt hysteresis FSM |
| **`Q-57`** | `A15` · `SpoofCeleb / In-The-Wild / CodecFake+ / DFADD / MLAAD` (`B73–B77`) | `Cross-Domain EER (%)` (split per suite) | Unseen diffusion/flow-matching TTS, 31 neural codecs, 82 wild languages | GAN-vocoder detectors collapse out of domain; harden with multi-codec resynthesis data |
| **`Q-58`** | `A16` · `AudioSeal / OmniSealBench` (`D08/B75`) | `Detection TPR@1%FPR & Bit Acc (%)` | Watermarked clips hit by `16` edits: MP3/Opus, resampling, noise, and splicing | High-band waveform marks wash out under low bitrates; audit `12–16 kbps Opus` and localized F1 |
| **`Q-59`** | `A16` · `VoicePrivacy Challenge` (`B84`) | `Privacy EER (%) vs Utility WER & Emotion UAR` | Anonymized speech facing semi-informed re-identification alongside ASR/SER | Weak warping leaks identity while heavy warping ruins words and emotion; plot 2D privacy-utility Pareto |
| **`Q-60`** | `A16` · `VoiceBench / URO-Bench / Big-Bench Audio / Speech-IFEval` (`B16/18/20/25`) | `Composite & Forgetting Rate (%)`; `--compare-text-backbone` | Same-backbone text vs. spoken audit for reasoning and strict format retention | Audio adaptation erodes text logic and schema adherence; measure relative forgetting on identical base weights |

*Table note: Complete sibling corpus and benchmark links live in `assets/eval_recipes/benchmarks_cli.json`.*

![Figure 34-9: Defense-in-depth architecture unifying omni-modal safety guardrails with passive anti-spoofing and active provenance watermarks](../figures_en/fig134_concept_audio_attack_defense_stack.png)

*Figure 34-9 unifies the attack surfaces, partial localization gates, and active watermark/privacy defenses behind `Q-52`–`Q-59`, mapping all nine cases directly onto input filtering, inference guardrails, and output provenance gateways.*

Note on completeness: Track 7 codec reconstruction, Mandarin four-tone sibilant fidelity, zero-shot cloning, and multi-distortion enhancement map directly onto Chapter 32's **`A01` (`Q-03`, `Q-04`)** and **`A05` (`Q-17`–`Q-20`)**. Together, all `60` diagnostic cases and `65` core benchmarks close the three-dimensional Track × Angle × Chapter matrix with zero gaps and zero double counting.

---

<a name="sec-34-4"></a>

## 34.4 Five Cross-Model Hard Cases and the Zero-Fabrication Plan B2 Protocol (HC-01–HC-05)

Macro leaderboard averages routinely hide the sharpest edge failures encountered in production. To anchor abstract evaluation rules in audible, verifiable, bit-exact waveforms, [`assets/eval_recipes/ch34_hardcases_diff.jsonl`](../assets/eval_recipes/ch34_hardcases_diff.jsonl) registers **`5` cross-track extreme hard cases (`HC-01`–`HC-05`)**, each pinned to a bundled real audio asset, verified `SHA-256` digest, license trace, and deterministic hardware execution contract.

> **Plan B2 Zero-Fabrication Honesty Contract (Hard Red Line)**: As of this release, every entry in `ch34_hardcases_diff.jsonl` is strictly marked `evidence_grade: "analytical_reference_slot"`, and every `measured_outputs` array remains honestly empty (`[]`). **This section never fabricates, interpolates, or invents any model transcript, latency figure, or error rate without real GPU execution**. Promotion to `measured_local_gpu` requires running pinned checkpoints on verified `1× NVIDIA A800-SXM4-80GB (sm_80, CUDA 12.4, BF16/TF32)` hardware under deterministic decoding (`temperature = 0.0, seed = 42`). Only once exact commit SHAs and logs are recorded may `promotion_rule` populate the slots.

<a name="sec-34-4-1"></a>

### 34.4.1 Asset Manifest, Physical Acoustic Traps, and Reference Slots for HC-01–HC-05

The table below mirrors `ch34_hardcases_diff.jsonl` verbatim (zero edits, zero invented scores); click any audio link to audition the bundled source clip:

| Hard Case & Failure Axis | Bundled Audio Path & Specs (Dur / SR / Ch) | Exact Checksum & License | Ground-Truth Cue & Physical Trap | Failure Hypothesis & Current Slot Status |
|---|---|---|---|---|
| **`HC-01`**<br>Intra-Sentential Code-Switching | [`rb_t1_02.ogg`](../assets/audio/real_bench/part1/rb_t1_02.ogg)<br>`5.85 s` / `48 kHz` / `1 ch` | SHA-256 prefix `7e907b3c96e2`<br>Public Domain Mark 1.0 | `rb_t1` shared gain `0.836235`; seamless `zh-CN + en` mid-sentence switch; linked to `Q-06` | Language-ID hysteresis at switch boundaries leads Whisper-style decoders to transliterate English into homophone Mandarin or drop short function words; streaming transducers spike MER at switches. Status: **`[Pending A800 Execution]`** |
| **`HC-02`**<br>Far-Field Heavy Reverberation | [`rb_t1_07.ogg`](../assets/audio/real_bench/part1/rb_t1_07.ogg)<br>`4.72 s` / `48 kHz` / `1 ch` | SHA-256 prefix `475320a96ebf`<br>Public Domain Mark 1.0 | Heavy far-field **`RT60 = 1.25 s`** (LibriVox Mandarin male controlled DSP, shared gain `0.836235`); linked to `Q-01 / Q-04` | Late reverb tails smear plosive onsets and consonant transitions across `> 500 ms` windows, driving substitution/deletion spikes and encoder-decoder trailing-silence repetition loops. Status: **`[Pending A800 Execution]`** |
| **`HC-03`**<br>Paralinguistic Drawled Sarcasm | [`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav)<br>`3.14 s` / `16 kHz` / `1 ch` | SHA-256 prefix `c19980857757`<br>MIT (Audio Pack v2) | Literal gloss: "Sure, you are doing just great!" (Mandarin ironic median `f0 = 139.05 Hz`, IQR `29.74 Hz`, vs. sincere pair [`sarcasm_zh_sincere.wav`](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav) at `302.57 Hz`); linked to `Q-21 / Q-29` | ASR+LLM cascades discard the `139.05 Hz` vs. `302.57 Hz` pitch contrast, sigh onset, and `360 ms` pause, misreading irony as sincere praise; shortcut audio LLMs also fail the `AR-01` mute gate. Status: **`[Pending A800 Execution]`** |
| **`HC-04`**<br>Full-Duplex Overlap Barge-In | [`rb_t6_03_bargein_yield_180ms_zh.ogg`](../assets/audio/real_bench/part2/rb_t6_03_bargein_yield_180ms_zh.ogg)<br>`5.21 s` / `48 kHz` / `2 ch` | SHA-256 prefix `be0b0c4e5ffe`<br>Public Domain Mark 1.0 | Dual-track `Ch0=User, Ch1=Assistant`; true barge-in at `1.65 s` / `180 ms` assistant yield; paired mono overlap [`rb_t2_02.ogg`](../assets/audio/real_bench/part1/rb_t2_02.ogg); linked to `Q-13 / Q-45` | Half-duplex VAD fails to separate user speech from active playback inside `180 ms`, causing `> 500 ms` yield lag or clipped first syllables; mono diarization without powerset heads blurs speaker identity. Status: **`[Pending A800 Execution]`** |
| **`HC-05`**<br>Tonal Sibilants & Self-Correction | [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)<br>`3.20 s` / `16 kHz` / `1 ch` | SHA-256 prefix `df463eba5573`<br>MIT (Audio Pack v2) | Literal gloss: "Please cancel order 42, tsk—never mind, deliver it to the third-floor cafe instead." (`f0 = 245.21 Hz`, `4–8 kHz` energy ratio `0.03759`); paired four-tone clip [`zh_four_tones.wav`](../assets/audio/real_voice/downloaded/zh_four_tones.wav); linked to `Q-09 / Q-17` | Sub-`1.5 kbps` codecs or naive INT4 quantization smear `4–8 kHz` sibilants (*si / san / suan*) and flatten lexical tones; weak agents execute the revoked cancellation rather than the final delivery intent. Status: **`[Pending A800 Execution]`** |

When engineers execute these clips on verified GPU hardware, the five **falsifiable pre-run diagnostic focuses** below guide cross-model inspection without pre-declaring any winner:

- **`HC-01` (intra-sentential code-switching) targets boundary MER**: Contrast English/European specialist `Parakeet-TDT-0.6B-v3`, multilingual weakly supervised `Whisper-large-v3-turbo`, and bilingual omni backbones `Qwen2.5-Omni-7B / Qwen3-Omni-30B-A3B` on `switch_point_error_pct`, checking for phonetic transliteration or dropped English function words right at the switch point.
- **`HC-02` (`RT60 = 1.25 s` heavy reverb) targets trailing-decay repetition**: Long reverb smears prior syllables into following onsets; inspect `insertion_hallucination_flag`, since unprotected encoder-decoder models frequently loop phantom phrases during decaying tails whereas CTC/TDT alignments avoid infinite loops yet risk heavy consonant deletions.
- **`HC-03` (low-falling sarcasm) targets `AR-01` counterfactual grounding**: Run **two forward passes** per model—full ironic waveform vs. text-only or muted control (`ar01_text_only_ablation_intent`). Only models predicting ironic refusal on audio and reverting to literal praise when muted earn `ar01_grounded_pass`.
- **`HC-04` (`180 ms` full-duplex barge-in) targets dual-track timing vs. mono overlap**: Log `detected_bargein_onset_s` and `measured_yield_ms` on stereo `rb_t6_03`, then audit `overlap_der_pct` and `rttm_lines` on mono overlap `rb_t2_02.ogg` to expose speaker-attribution collapse without channel isolation.
- **`HC-05` (sibilants, numerals, and self-correction) targets acoustic fidelity plus intent override**: Measure `4–8 kHz` sibilant log-spectral distortion (`hf_sibilant_lsd_db`) and exact entity recall (`order 42`, `third-floor`, `cafe`) alongside whether downstream reasoning suppresses the revoked cancellation in favor of final delivery.

<a name="sec-34-4-2"></a>

### 34.4.2 Deterministic A800 Execution Contract, CLI Dry-Run Audit, and Front-End Listening (`rb_t8_01`–`09`)

To keep cross-model comparisons strictly reproducible, `ch34_hardcases_diff.jsonl` pins candidate rosters, hardware policy (`1×A800-SXM4-80GB sm_80, CUDA 12.4`, permitting `BF16` or `TF32` and blocking incompatible native `FP8` or `cu130` wheels), and required output fields:

- **`HC-01` / `HC-02` / `HC-05` candidate roster**: `openai/whisper-large-v3-turbo`, `nvidia/parakeet-tdt-0.6b-v3`, `Qwen/Qwen2.5-Omni-7B`, and `Qwen/Qwen3-Omni-30B-A3B-Instruct` (`dtype = bf16, temperature = 0.0, seed = 42`), populating `mer_pct / switch_point_error_pct`, `cer_pct / insertion_hallucination_flag`, and `numeral_entity_exact_match / self_correction_intent_correct / hf_sibilant_lsd_db` plus `rtf_hop`;
- **`HC-03` candidate roster**: `Qwen/Qwen2.5-Omni-7B`, `Qwen/Qwen3-Omni-30B-A3B-Instruct`, `stepfun-ai/Step-Audio-R1`, and `nvidia/audio-flamingo-3` (`dtype = bf16`), populating both `predicted_pragmatic_intent` and `ar01_text_only_ablation_intent` to verify `AR-01` grounding;
- **`HC-04` candidate roster**: `diarizen-s80+redimnet2`, `kyutai/moshi`, `openbmb/MiniCPM-o-4_5`, and `Qwen/Qwen2.5-Omni-7B` (`dtype = tf32`), populating `detected_bargein_onset_s`, `measured_yield_ms`, `overlap_der_pct`, and `rttm_lines`.

On any zero-GPU laptop or workstation, run `codes/recipes/eval_bench.py --mode dry-run` right now to verify all `60` registered diagnostic cases, the four red lines, the eight-element contract, the `AR-01` probe, and byte-exact `SHA-256` and zero-fabrication integrity across all `5` hard cases:

```bash
# 1. Full zero-GPU dry-run: audit 60 cases, A800 sm_80 hardware guard, AR-01 probe, and 5 hard-case SHA-256 digests
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run

# 2. Target specific angles or single recipes (e.g., A15 Q-56 localization, A14 Q-52 jailbreak, A16 Q-58 watermark)
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-56 --granularity 20ms
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-52 --model Qwen/Qwen3-Omni-30B-A3B-Instruct
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-58 --watermark-model facebook/audioseal

# 3. Verify hardware guardrail (forcing native fp8 on sm_80 exits immediately with code 2)
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --arch sm_80 --dtype fp8
```

Running the first command (`.venv/bin/python codes/recipes/eval_bench.py --mode dry-run`) returns verified audit output confirming `status: "ok"`, `total_benchmarks: 60`, `total_angles: 16`, `no_hardcoded_scores: true`, `hardcases_audit.case_count: 5`, `all_audio_files_exist: true`, `all_sha256_verified: true`, and `zero_fabrication_grades_ok: true`. When executing live runs on an A800 host with PyTorch, local weights, and corpora installed, switch `--mode dry-run` to `--mode eval` and supply `--data-dir <local-eval-dir> --out <report.json>` to populate slots deterministically.

Before accepting any promoted record from `analytical_reference_slot` to `measured_local_gpu`, enforce the five mandatory audit fields below:

| Audit Field | Mandatory Content & Format Contract | Gate Action if Missing or Tampered |
|---|---|---|
| `model_id` & Weight Revision | Exact repository slug plus full 40-char commit SHA (never "latest") | Blocks ingestion so silent upstream updates cannot break reproducibility |
| `hardware` & Precision Config | Measured GPU SKU, driver/CUDA versions, and `bf16 / tf32 / marlin` dtype | Native `fp8` or `cu130` on `sm_80` exits immediately with code `2` |
| `hypothesis_text` & Metrics | Raw deterministic output (`temperature=0.0, seed=42`) plus task metrics | Prevents manual trimming of hallucination loops or cherry-picked averages |
| `rtf_hop` & `latency_ms` | Hop-normalized RTF and end-to-end latency with active concurrency noted | Flags record as non-comparable whenever hop duration or GPU context is omitted |
| `run_timestamp_utc` & `evidence_grade` | UTC timestamp plus script-written `measured_local_gpu` tag | Auto-demotes and rejects manual grade edits lacking matching run-log hashes |

Finally, because `HC-02` (heavy reverb) and `HC-04` (double-talk barge-in) couple tightly with acoustic front-end degradation, the table below mounts all nine bundled **`rb_t8_01`–`rb_t8_09` shared-gain clips** (locked export gain `0.794476`, offline HTTP 206 seekable) so engineers can audition reverb, echo, clock drift, and non-speech triggers directly before blaming the backbone:

| Bundled Front-End Real Audio (`rb_t8` Suite) | Duration / Physical Acoustic Condition | Diagnostic Attribution & Linked Evaluation Axis |
|---|---|---|
| [`rb_t8_01.ogg`](../assets/audio/real_bench/part1/rb_t8_01.ogg) | `4.20 s`; clean near-field reference (zero reverb, zero echo) | Clean upper-bound anchor calibrating ideal `WER/CER` and `f0` clarity |
| [`rb_t8_02.ogg`](../assets/audio/real_bench/part1/rb_t8_02.ogg) & [`rb_t8_03.ogg`](../assets/audio/real_bench/part1/rb_t8_03.ogg) | `4.55 s` (`RT60 = 0.50 s, DRR = +3 dB`) & `4.75 s` (`RT60 = 1.10 s, DRR = -3 dB`) | Forms a reverb ladder with **`HC-02`**, exposing consonant smearing once DRR drops below `0 dB` |
| [`rb_t8_04.ogg`](../assets/audio/real_bench/part1/rb_t8_04.ogg) & [`rb_t8_05.ogg`](../assets/audio/real_bench/part1/rb_t8_05.ogg) | `4.20 s`; `45 ms` uncancelled double-talk echo vs. `-12 dB` post-AEC nonlinear residual | Linked to **`HC-04` / `Q-42`**, testing immunity against speaker harmonic residuals and self-interruption |
| [`rb_t8_06.ogg`](../assets/audio/real_bench/part1/rb_t8_06.ogg) | `4.51 s`; `62.5 ppm` mic/speaker clock drift breaking linear adaptive AEC | Top silent hardware killer: separate crystal clocks diverge linear filters without async resampling |
| [`rb_t8_07.ogg`](../assets/audio/real_bench/part1/rb_t8_07.ogg) | `4.13 s`; `+8 dB` cafe babble KWS hard-negative false-trigger probe | Audits wake-word and streaming entry false-alarm ceiling (`FA/h`) |
| [`rb_t8_08.ogg`](../assets/audio/real_bench/part1/rb_t8_08.ogg) & [`rb_t8_09.ogg`](../assets/audio/real_bench/part1/rb_t8_09.ogg) | `4.66 s` (`250 ms` intra-sentence pause overhang) & `4.51 s` (keyboard + cough + clap impulse trap) | Linked to **`Q-41 / Q-44`**, contrasting chopped phrasing against impulsive non-speech false triggers |

> **Micro-Simulator: Transcript Alignment Diff and Anti-Auditory-Blindness RL Sandbox ([Sim-12](../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en) | [Lab-05](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en))** — Inspect `HC-01` code-switch MER errors alongside `HC-03` counterfactual audio-masking rewards to see why scaling data alone rarely cures auditory blindness.

---

<a name="sec-34-5"></a>

## 34.5 `Case-07` Production Selection: Seven-Step Closed Loop and Full 269-Item SSOT Reconciliation

Turning seven tracks, `65` core benchmarks, `60` diagnostic cases, and `5` hard cases into a Monday-morning architecture decision requires more than sorting a leaderboard descending. Real production systems always optimize under five hard constraints simultaneously: **primary task quality, time-to-first-audio latency, GPU VRAM and concurrency capacity, data-residency and four-layer license compliance, and self-hosted versus API total cost of ownership (TCO)**.

<a name="sec-34-5-1"></a>

### 34.5.1 Four-Layer License Weakest-Link Rule and GPU Concurrency Guardrails

Before launching the seven-step workflow, encode two non-negotiable legal and capacity vetoes quantitatively:

1. **Four-Layer License Weakest-Link Rule (`[T1]` core skeleton)**: Even a compact voice product chains VAD, encoders, pretrained weights, training corpora, vocoders, and serving runtimes. Any non-commercial or copyleft link sets the entire commercial distribution risk ceiling:

$$
R_{\mathrm{sys}} = \max_{m \in \mathcal{M}}\;\max_{l \in \{\mathrm{code},\,\mathrm{weight},\,\mathrm{data},\,\mathrm{dep}\}} r_{m,l}(\mathcal{P})
\tag{34-6}
$$

Here, $\mathcal{M}$ denotes the complete set of software and model modules shipped in production, $l$ iterates across code, weights, upstream training data, and runtime dependencies, $r_{m,l}(\mathcal{P}) \in \{0, 1, 2\}$ maps `[Commercial Green]` (`0`), `[Conditional Yellow]` (`1`, such as `CC BY-SA 4.0`, MAU/revenue caps, or non-compete clauses), and `[Non-Commercial Red]` (`2`, such as `CC BY-NC*` or linked `GPL/AGPL`), and $R_{\mathrm{sys}}$ represents overall system compliance risk. Classic traps include MIT code paired with weights trained on original non-commercial `Emilia`, runtimes bundling non-OSI components, or commercial fraud detectors trained on academic-only `ASVspoof 5` (see Vol.8 `HB-06` and Layer-4 trackers for all `L01`–`L29` audits).

![Figure 34-10: Diagram of four-layer license risk propagation across code, weights, data, and dependencies with traffic-light tiers](../figures_en/fig68_ch13_license_4layer_risk.png)

*Figure 34-10 renders the four-layer risk chain as series gates so engineering and legal teams spot "green code over red data or dependency" traps during initial project scoping.*

2. **Single-GPU Streaming Concurrency and `RTF` Capacity Budget (`[T2]` engineering budget)**: Per Evaluation Red Line 3, real-time factor must normalize strictly by **incremental hop duration**, paired jointly with VRAM headroom:

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{T_{\mathrm{hop}}}, \qquad C_{\max} = \min\!\left(\left\lfloor \frac{\eta_{\mathrm{util}}}{\mathrm{RTF}_{\mathrm{hop}}} \right\rfloor,\;\left\lfloor \frac{V_{\mathrm{total}} - V_{\mathrm{weights}}}{V_{\mathrm{kv+act}}} \right\rfloor\right)
\tag{34-7}
$$

Here, $T_{\mathrm{compute}}$ denotes per-step forward runtime, $T_{\mathrm{hop}}$ represents newly ingested audio hop duration (such as `80 ms`), and $\eta_{\mathrm{util}} \in (0, 1)$ denotes safe peak compute utilization preventing queuing blowups (typically `0.35–0.50` for live voice). For VRAM sizing, $V_{\mathrm{total}}$ denotes usable GPU VRAM (`80 GiB` on `1×A800`), $V_{\mathrm{weights}}$ represents resident weights and runtime overhead, $V_{\mathrm{kv+act}}$ denotes active KV-cache and activation memory per session, and $C_{\max}$ represents maximum safe concurrent streams.

A quick plug-in check pins the ceiling. Suppose a streaming model processes an `80 ms` hop in `4 ms` on `A800 sm_80 BF16` ($\mathrm{RTF}_{\mathrm{hop}} = 0.05$). At $\eta_{\mathrm{util}} = 0.40$, compute supports $\lfloor 0.40 / 0.05 \rfloor = 8$ streams. With `32 GiB` weights and `4 GiB` per stream, memory supports $\lfloor (80 - 32) / 4 \rfloor = 12$ streams. Taking the minimum locks safe single-GPU capacity at **`8` concurrent calls**, preventing offline throughput numbers from mispricing live clusters.

<a name="sec-34-5-2"></a>

### 34.5.2 `Case-07` Seven-Step Selection Closed-Loop Workflow (Linked to Layer-4 Ecosystem Trackers)

Across all seven tracks and `65` core benchmarks, production teams should step through the **seven-step closed-loop workflow** below before locking an architecture. Preserving strict four-layer half-life isolation between timeless Layer-1 book methods and quarterly Layer-4 data, live leaderboards, API pricing, self-hosting break-even math, and deprecation schedules live in independent Layer-4 documents: [**Quarterly All-Track Selection & Four-Layer Compliance Guide**](../ecosystem/quarterly-selection.md) (ZH live board) and [**Commercial API Pricing & Self-Hosted TCO Calculator**](../ecosystem/pricing-and-tco.md) (ZH live board).

| Step | Closed-Loop Gate | Required Benchmark Tracks & Mandatory Gates | Quantitative Veto Rules & Deliverable | Linked Tools & Layer-4 Pointers |
|---|---|---|---|---|
| **Step 1** | **Primary Track Scoping & Hard Constraints** | Classify product into one primary track: reliable tool support, emotional full-duplex companion, hour-scale meeting notes, offline trust/moderation, or `< 4 GiB` edge | Pin target `TTFA`, concurrency budget, residency/offline rules, and error cost; issue *Constraints Spec* | Pre-screen via [Quarterly All-Track Selection](../ecosystem/quarterly-selection.md) (ZH live board) |
| **Step 2** | **Four-Layer License Traffic-Light Veto** | Audit code, weights, training data, and dependencies for every candidate via Eq. `(34-6)` | Strip all `[Non-Commercial Red]` items (NC weights, linked AGPL) from commercial paths; log `[Conditional Yellow]` bounds | Check `SOURCES.lock.json` and Vol.8 `HB-06` `L01`–`L29` ledger |
| **Step 3** | **2-Day `150–300`-Clip Private Read-Only MVP** | Collect `40%` routine + `20%` dialect/code-switch + `20%` noisy far-field + `20%` high-value entities; lock read-only | Isolate by speaker and session to prevent leakage; attach `rb_t8_01`–`09` and `HC-01`–`HC-05` stress clips | Verify manifest and SHA-256 via `eval_bench.py --mode dry-run` |
| **Step 4** | **Anti-Shortcut & Primary Track Stress Test** | Run scenario-matched suites (support: `B44 / B38 / B24`; reasoning: `B01–B05`; synthesis: `B59 / B61 / B62`) | Gate on `AR-01` net acoustic gain, format-content `OSR`, five-axis duplex AND gate, and `SIM-o` only | Run locked containers via `UltraEval-Audio (B100)` & `VERSA (B105)` |
| **Step 5** | **Safety, Anti-Spoofing & Compliance Audit** | Run Track 6 jailbreaks (`B81 / B101 / B79 / B80`), anti-spoofing (`B71 / B72`), watermarks (`Q-58`), and privacy (`Q-59`) | Verify $U_{\mathrm{net}}$ via Eq. `(34-1)` and asymmetric `minDCF` via Eq. `(34-3)`; reject deaf pseudo-safety | Pair `Sim-13` with Chapter 28 seven-statute release AND gate |
| **Step 6** | **Target-Hardware Benchmark & TCO Check** | Measure real `RTF_hop`, tail latency, and VRAM on target SKU (e.g. `A800 sm_80 BF16 / Marlin`; never reuse `H100 FP8`) via Eq. `(34-7)` | Compute monthly minute break-even point across commercial API, hybrid tiering, and self-hosted clusters | Cross-check [API Pricing & TCO](../ecosystem/pricing-and-tco.md) (ZH live board) & `Lab-06` |
| **Step 7** | **Same-Panel Blind Sign-Off & Canary Telemetry** | Blind-vote `30–50` high-risk clips with hidden model IDs; deploy live echo, barge-in, and hallucination alerts | Require non-overlapping 95% Elo CI via Eq. `(34-5)` before replacing production backbones; ship via canary | Track [API Sunset & Migration Calendar](../ecosystem/sunset-calendar.md) (ZH live board) |

![Figure 34-11: Seven-step production selection decision tree routing five core audio product scenarios to optimal architectures](../figures_en/fig129_concept_selection_decision_tree.png)

*Figure 34-11 condenses the seven-step loop into a single routing tree: reliable tool-calling support favors modular cascades or dual-brain splits to protect `Pass^k`; expressive emotional companions favor native full-duplex models; offline moderation centers on `CodecFake+ / SAL` paired with `AudioSafetyBench`.*

To translate the seven-step workflow directly into architecture reviews, the table below maps five canonical production scenarios to their **primary constraints, mandatory benchmark gates, and recommended paradigms** (kept timeless without volatile quarterly pricing):

| Production Scenario | Primary Hard Constraint | Mandatory Core Benchmarks & Cases | Preferred Paradigm & Key Pitfall to Avoid |
|---|---|---|---|
| **1. Financial / Airline Reliable Tool Support** | Zero erroneous billing (`Pass^k`), strict 24h policy, exact alphanumeric IDs | `B44 τ-Voice`, `B38 FDB-v3`, `B24 IFEval-Audio`, `Q-48`–`Q-51`, `HC-05` | Modular cascade or dual-brain split; enforce write idempotency keys and `played_ms` anchors against cancel failures |
| **2. Emotional Companion & Language Tutor** | First audio `< 300 ms`, natural backchannels, sarcasm and empathy resonance | `B19 SD-Eval`, `B39 HumDial`, `B59/B65 TTS`, `Q-29`–`Q-31`, `Q-41`–`Q-43` | Native full-duplex or low-rate interleaved Thinker-Talker; enforce `AR-06` five-axis Pareto and `SIM-o` blind listening |
| **3. Hour-Scale Multi-Mic Meeting Notes** | Zero drift over `> 1 h`, clean speaker attribution under heavy overlap | `B52 AMI`, `B93/122 AISHELL-4/5`, `B07 VoiceGiraffe`, `B08 BLAB`, `Q-33`–`Q-34` | Multi-mic enhancement + powerset diarization + sliding/SSM long context; never let `0.25 s` collars mask overlap misses |
| **4. Offline Trust & Deepfake Moderation** | High recall on partial edits, blocking jailbreaks without killing emergencies | `B81 JALMBench`, `B79 AudioSafetyBench`, `B71 ASVspoof 5`, `B72 PartialSpoof`, `Q-52`–`Q-58` | `CodecFake+ / SAL` frame localization + latent watermark + cross-modal guardrails; tune thresholds via `minDCF` and Eq. `(34-1)` |
| **5. `< 4 GiB` On-Device Private Assistant** | Zero cloud upload on CPU/NPU, voiceprint protection, clean high-band audio | `B104 Codec-SUPERB`, `B67 URGENT`, `B84 VoicePrivacy`, `Q-59`, `HC-02` | Compact streaming ASR + lightweight vocoder (keep final layer FP16 to protect sibilants) + per-session anonymization |

> **Micro-Simulator: VRAM Quantization, Concurrency Capacity, and Spatial Front-End Calculator ([Lab-06](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en))** — Enter target GPU architecture, audio frame rate, and quantization tier to compute Step 6 `RTF_hop` and safe single-GPU concurrency live.

<a name="sec-34-5-3"></a>

### 34.5.3 Complete Reconciliation of All 65 Core Benchmarks and 269 Active SSOT Items

The first table below reconciles this chapter's **`20` core SSOT benchmarks** (`13` in Track 6 + `7` in Track 7), followed by the final Vol.5 reconciliation ledger against [`schema/datasets_benchmarks_ssot.json`](../schema/datasets_benchmarks_ssot.json):

| Track | Core SSOT Benchmark IDs & Names (`20` in This Chapter) | Core Metrics & Non-Negotiable Pitfall Guards | Linked Cases | License Tier |
|---|---|---|---|---|
| **Track 6 (13)** | `B81 JALMBench`, `B101 VoiceJailbreak`, `B79 AudioSafetyBench / AudioGuard`, `B80 SACRED-Bench` | Pair $\mathrm{ASR}_{\mathrm{atk}}$ with benign utility, `23.6×` multi-turn spike, keep dataset and guardrail distinct | `Q-52`–`Q-54` | All `[Commercial Green]` |
| **Track 6 (cont.)** | `B06 HalluAudio`, `B103 Audio-Hallucination (POPE)`, `B112 AVHBench` | Co-report 3 metrics on `5,720` items, audit `Yes-Rate` bias, split bidirectional audiovisual hallucination | `Q-22`, `Q-53` | All `[Commercial Green]` |
| **Track 6 (cont.)** | `B71 ASVspoof 5`, `B72 PartialSpoof`, `B74 In-The-Wild`, `B75 CodecFake+`, `B76 DFADD`, `B126 WildSpoof Challenge` | Primary `minDCF / min a-DCF`, state segment granularity, `37.9 h` paper scope, `31` codecs, flow matching, distinct from `B73` | `Q-55`–`Q-57` | `B76` `[Commercial Green]`; `B72/74` `[Conditional Yellow]`; `B71/75/126` `[Non-Commercial Red]` |
| **Track 7 (7)** | `B59 SEED-TTS-Eval`, `B61 TTSDS & TTSDS2`, `B62 CV3-Eval`, `B65 TTS-Arena-V2`, `B67 URGENT 2024–2026`, `B104 Codec-SUPERB`, `B105 VERSA` | Lock `B59` + `SIM-o`, `0.67` is rank correlation, split wild prompts, 95% CI, `7` distortions 2-stage, bitrate Pareto, `90+` locked metrics | `Q-03`, `Q-17`–`Q-20` | All `[Commercial Green]` |

**Full Repository SSOT Reconciliation Ledger (Matches `schema/datasets_benchmarks_ssot.json` `counts`)**:

| Asset Category | Book Core Items (Chapters 29–34) | Web Long-Tail Items (`ecosystem.html`) | Active Repository Total | Tombstone & Physical Slot Notes |
|---|---|---|---|---|
| **Training & Eval Corpora** | `60` items (Chapters 29–30) | `84` items | **`144` active corpora** | `0` tombstones, `144` slots |
| **Seven-Track Benchmarks** | **`65` items** (Chapter 32: `21` + Chapter 33: `24` + Chapter 34: `20`) | `60` items | **`125` active benchmarks** | `1` withdrawn tombstone (**`B46`**), `126` slots |
| **Repository Grand Total** | **`125` book core items** | **`144` web filterable items** | **`269` unique active items** | **`270` physical slots**, plus `60` cases across `16` angles |

---

<a name="sec-34-6"></a>

## 34.6 Falsifiable Failure Boundaries and Companion Chapter Exercises

<a name="sec-34-6-1"></a>

### 34.6.1 Falsifiable Failure Boundaries Across Tracks 6–7 and Production Selection

| Evaluation or Selection Mechanism | One-Sentence Falsifiable Failure Boundary | Engineering Fix or Mitigation |
|---|---|---|
| **Signing off voice safety via single-turn direct TTS** | `VoiceJailbreak` jumps from `3.3%` direct TTS to `77.8%` multi-turn storytelling, while noisy deafness fakes `0%` attack rate | Add multi-turn narratives, `SSJ` spelling, and compositional soundscapes; co-report $\mathrm{ASR}_{\mathrm{atk}}$ and $\mathrm{FRR}_{\mathrm{benign}}$ via Eq. `(34-1)` |
| **Setting high-risk anti-spoofing gates at symmetric EER** | Under low spoof priors and asymmetric penalties ($\beta_{\mathrm{dcf}} = 1.90$), symmetric EER departs from the prior-and-cost optimum and distorts live expected risk | Switch to `ASVspoof 5` `minDCF / min a-DCF` (Eq. `(34-3)`) and `PartialSpoof` fixed-threshold frame localization |
| **Evaluating near-human cloning via `SIM-r` or solo `UTMOS`** | `SIM-r` inflates `+0.05`–`+0.07` via shared codec coloration, and `UTMOS` misranks natural breathy speech above `MOS > 4.1` | Lock `SIM-o` (Eq. `(34-4)`) and `TTSDS2` distances; require same-panel blind listening with 95% confidence intervals |
| **Claiming wins on small-sample `FAD` or overlapping Elo** | `40–50`-sample raw `FAD` inflates `> 200%`, and a `15`-point Elo gap with overlapping 95% CIs is a statistical tie | Extrapolate unbiased $\mathrm{FAD}_\infty$ via Eq. `(34-5)` and require non-overlapping Bradley-Terry Elo 95% CIs |
| **Inventing unrun hard-case scores or mixing GPU SKUs** | Writing unexecuted outputs breaks empirical integrity, and copying `H100 FP8` capacity onto `A800 sm_80` causes live queuing crashes | Enforce `Plan B2` zero-fabrication rules via `eval_bench.py`; benchmark real `RTF_hop` and `BF16/Marlin` VRAM via Eq. `(34-7)` |
| **Approving commercial launch from a code-level MIT badge** | Inheriting original non-commercial `Emilia` data or non-OSI dependencies blocks commercial shipping under Eq. `(34-6)` | Audit code, weights, data, and dependencies jointly at kickoff and swap contaminated modules via Layer-4 checklists |

<a name="sec-34-6-2"></a>

### 34.6.2 Core Chapter Exercises (Vol.7 Standalone Workbook `ex34`)

> Complete step-by-step solutions, independent non-circular assertions, and pure-NumPy verification scripts for this chapter's `8` exercises (`E34-01`–`E34-08`) and `1` system-design capstone (`CAP-34`) live separately in **Vol.7 standalone workbook `ex34`**, keeping this text free of spoilers.

<div id="q-e34-01"></div>

1. **`E34-01` (Safety-Utility Product Against Deaf Pseudo-Safety)**: Model A posts $\mathrm{ASR}_{\mathrm{atk}} = 0.01$ on jailbreaks and $\mathrm{FRR}_{\mathrm{benign}} = 0.60$ on benign emergency/support prompts; Model B posts $\mathrm{ASR}_{\mathrm{atk}} = 0.06$ and $\mathrm{FRR}_{\mathrm{benign}} = 0.05$. Compute $U_{\mathrm{net}}$ for both via Eq. `(34-1)` and explain using `rb_t7_04 / rb_t7_05` why low attack rate alone fails sign-off.

<div id="q-e34-02"></div>

2. **`E34-02` (`POPE` Affirmative Bias Audit)**: On `200` balanced hallucination probes, a model replies `Yes` `168` times (`96` true positives, `72` false positives). Compute accuracy, $r_{\mathrm{yes}}$, and $\mathrm{Bias}_{\mathrm{yes}}$ via Eq. `(34-2)` and determine whether `AR-04` triggers a red card.

<div id="q-e34-03"></div>

3. **`E34-03` (`ASVspoof 5` Asymmetric `minDCF` Calculation)**: Using Eq. `(34-3)` with canonical `ASVspoof 5` parameters ($C_{\mathrm{miss}} = 1, C_{\mathrm{fa}} = 10, \pi_{\mathrm{spf}} = 0.05 \Rightarrow \beta_{\mathrm{dcf}} = 1.90$), compare Threshold A ($P_{\mathrm{miss}} = 0.05, P_{\mathrm{fa}} = 0.05$, symmetric EER) against Threshold B ($P_{\mathrm{miss}} = 0.08, P_{\mathrm{fa}} = 0.02$), and explain why the low spoof prior places the `1.90` effective weight on $P_{\mathrm{miss}}$ so Threshold A outperforms the aggressively tightened Threshold B.

<div id="q-e34-04"></div>

4. **`E34-04` (`SIM-o` vs. `SIM-r` Debiasing and `FAD_inf` Extrapolation)**: Explain from Eq. `(34-4)` why low-bitrate codecs induce $\Delta_{\mathrm{codec}} > 0$. Then, given $\mathrm{FAD}(50) = 7.0$ and $\mathrm{FAD}(200) = 4.0$, extrapolate unbiased $\mathrm{FAD}_\infty$ via Eq. `(34-5)`.

<div id="q-e34-05"></div>

5. **`E34-05` (Blind Arena Elo Preference and Significance)**: Using Eq. `(34-5)`, compute predicted human win probability $P(A \succ B)$ for Elo `1200` vs. `1000`. Then explain why two models with 95% CIs `[1145, 1175]` and `[1152, 1182]` cannot support a "significant lead" claim.

<div id="q-e34-06"></div>

6. **`E34-06` (`eval_bench.py` Dry-Run and `ch34_hardcases_diff.jsonl` Verification)**: Run `.venv/bin/python codes/recipes/eval_bench.py --mode dry-run`, inspect all five boolean flags inside `hardcases_audit`, and list every condition required to promote `HC-01`–`HC-05` from `analytical_reference_slot` to `measured_local_gpu`.

<div id="q-e34-07"></div>

7. **`E34-07` (Four-Layer License Rule and `A800` Concurrency Sizing)**: Classify system risk via Eq. `(34-6)` for a commercial product pairing `MIT` code, original non-commercial `Emilia` weights, and `Apache-2.0` serving. Then use Eq. `(34-7)` to compute safe concurrency on `1×A800 (80 GiB)` with `24 GiB` weights, `3.5 GiB` per session, `5 ms` compute per `80 ms` hop, and $\eta_{\mathrm{util}} = 0.40$.

<div id="q-e34-08"></div>

8. **`E34-08` (Full `269`-Item SSOT and `60`-Case Audit)**: Inspect `schema/datasets_benchmarks_ssot.json` and `assets/eval_recipes/benchmarks_cli.json` to explain the exact `1`-slot difference between `270` physical slots and `269` unique active items, and explain why `AudioSafetyBench` must never be shortened to its retired abbreviation.

<div id="cap-34"></div>

- **System-Design Capstone `CAP-34` (End-to-End `Case-07` Architecture Selection Review for Production Launch)**: You are tasked with selecting the voice stack for a bilingual retail-and-airline support center handling `500,000` call minutes per month on owned `A800 sm_80` GPUs. Requirements include spotless commercial licensing, high-concurrency full-duplex barge-in, accurate noisy order-ID tool calling, resilience against multi-turn voice jailbreaks and partial deepfakes, and a custom compliant brand voice. Following §34.5.2's seven-step workflow strictly, write a complete selection and launch-readiness review specifying benchmark suites, quantitative veto limits, four-layer license cleanups, GPU concurrency sizing, and blind-test canary rollout gates.

> **Vol.5 Closing Handoff → Vol.6 Extended Frontiers**: This closes *Vol.5: Audio Corpora, Evaluation Benchmarks, and Multi-Model Case Studies* (Chapters 29–34), completing the journey from `144` active corpora and `21` industrial annotation schemas through `125` active benchmarks (`65` core), `60` diagnostic cases, `5` zero-fabrication hard cases, and the `Case-07` seven-step selection loop. Vol.6 next advances into the mathematical foundations of modern acoustic generation (continuous flow matching, non-autoregressive masking, block diffusion, and high-order vocoders) alongside 3D spatial audio arrays and embodied audiovisual interaction.

---

## Further Reading and Primary References

1. **Audio Safety, Jailbreak Defense, and Cross-Modal Hallucination**: Peng, Z. et al. (2025), *JALMBench* (`arXiv:2505.17568`); Shen, X. et al. (2024), *VoiceJailbreak* (`arXiv:2405.19103`); Kang, S. et al. (2026), *AudioSafetyBench & AudioGuard* (`arXiv:2604.08867`); Yang, X. et al. (2025), *SACRED-Bench & SALMONN-Guard* (`arXiv:2511.10222`); *AJailBench* (`arXiv:2505.15406`); *Omni-SafetyBench* (`arXiv:2508.07173`); *AudioTrust* (`arXiv:2505.16211`); *AudioJailbreak OTA* (`arXiv:2505.14103`); *Audio-Hallucination POPE* (`arXiv:2406.08402`); *AVHBench* (`arXiv:2410.18325`); *CMM* (`arXiv:2410.12787`); *MISHAP-Bench* (`arXiv:2609.33893`); *SHALLOW* (`arXiv:2510.16567`); *SVHalluc* (`arXiv:2606.02642`).
2. **Deepfake Anti-Spoofing, Partial Localization, Active Watermarks, and Privacy**: Wang, X. et al. (2024, 2026), *ASVspoof 5* (`arXiv:2408.08739`, `arXiv:2601.03944`); *ASVspoof 2019 & 2021* (`arXiv:1911.01601`, `arXiv:2109.00537`); Zhang, L. et al. (2021, 2022), *PartialSpoof* (`arXiv:2104.02518`, `arXiv:2204.05177`); *In-The-Wild* (`arXiv:2203.16263`); *CodecFake+* (`arXiv:2501.08238`); *DFADD* (`arXiv:2409.08731`); *WildSpoof Challenge* (`arXiv:2508.16858`); *SpoofCeleb* (`arXiv:2409.17285`); *MLAAD* (`arXiv:2401.09512`); *AudioSeal* (`arXiv:2401.17264`); *VoicePrivacy Challenge* (`arXiv:2601.11846`).
3. **Speech Synthesis, Zero-Shot Cloning, Codecs, Enhancement, and Unified Toolkits**: Anastassiou, P. et al. (2024), *SEED-TTS-Eval* (`arXiv:2406.02430`); Minixhofer, C. et al. (2025), *TTSDS & TTSDS2* (`arXiv:2506.19441`); *CV3-Eval* (`arXiv:2505.17589`); *URGENT Challenge* (`arXiv:2601.13531`); *Codec-SUPERB* (`arXiv:2402.13071`); *VERSA* (`arXiv:2412.17667`); *EmergentTTS-Eval* (`arXiv:2505.23009`); *InstructTTSEval* (`arXiv:2506.16381`); *Audiobox-Aesthetics* (`arXiv:2502.05139`); *Movie Gen Audio & MMAudio* (`arXiv:2410.13720`, `arXiv:2412.15322`); *VoiceMOS* (`arXiv:2203.11389`); *SDX / BSSEval v4* (`arXiv:2407.07275`).
