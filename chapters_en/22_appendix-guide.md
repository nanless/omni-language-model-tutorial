# Appendix B: Track Picker Card & Six-Layer Fault Triage Tree

🌐 [简体中文](../chapters/22_appendix-guide.md) ｜ **English**

This appendix is a desk-side **track picker and fault-triage pocket card**. Spend one minute in §22.1 picking the shortest path among three Guided Tracks before you start reading, or spend one minute in §22.3 walking the six-layer triage tree when production alarms fire. Static field timelines, venue tables, and paper lists now live in the interactive [Ecosystem Dashboard (`ecosystem.html`)](../site_en/ecosystem.html#tab-wizard) (§22.2).

> **Zero-GPU Triage Engine & Decoupled CLI**: Every six-layer attribution rule and all 12 cross-chapter diagnostics are implemented in pure NumPy in [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py). [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py) decouples them into **12 chapter diagnostic exercises (`--exercise E22-01..E22-12`)** and **8 on-call triage cards (`--triage-card C01..C08`)**, all wired into the unified CLI [`scripts/omni_lab.py`](../scripts/omni_lab.py).

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures / Labs | Experiments / Exercises |
|---|---|---|---|
| Three Guided Tracks, `omni-lab` commands & oral gate checks ([§22.1](#sec-22-1)) | — | Lab 5 | `omni_lab.py doctor / toy / check` |
| Single-source ecosystem dashboard, benchmarks & papers ([§22.2](#sec-22-2)) | — | [Ecosystem Dashboard](../site_en/ecosystem.html#tab-sota) | [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-0) |
| First-minute quick card & six-layer triage tree ([§22.3](#sec-22-3)) | Eq. (22-1)–Eq. (22-8) | Fig. 141, Fig. 84, Lab 4 | `--triage-card C01..C08` |
| 12 cross-chapter diagnostics standalone workbook ([§22.4](#sec-22-4)) | Eq. (22-1)–Eq. (22-8) | Fig. 84 | [`E22-01`](../exercises_en/ex22_appendix-guide.md#e22-01)–[`E22-12`](../exercises_en/ex22_appendix-guide.md#e22-12) |

---

<a name="sec-22-1"></a>

## 22.1 Three Guided Tracks & Unified CLI Command Card

Detailed week-by-week schedules for all 26 core documents live in Section 3 of [Overview & Navigation](00_overview.md) and [`docs/learning-path-en.md`](../docs/learning-path-en.md). The card below distills them into **three Guided Tracks** so you can pick mandatory chapters and skip-able modules in one minute:

| Guided Track | Target Reader | Required Spine & Hands-On Work | Skip on First Pass | Timeline & Deliverable |
|---|---|---|---|---|
| **Track 1 · 14-Day Core Sprint (`Omni-Mini`)** | Beginners, cross-domain learners, architects | [Overview](00_overview.md#omni-mini-14d) → [00a Quickstart](00a_quickstart.md) → [Ch 0–3](00_math-foundations.md) (signals & codecs) → [Ch 6](06_multistream-omni-architectures.md) (multi-stream) → [Ch 9](09_full-duplex-dialogue.md) (full-duplex) → [Ch 15](15_evaluation-benchmarks-selection.md) (eval red lines); 1 `omni-lab toy` per day | All `[★★]` sections, collapsed proofs, Ch 17–20, App C | `14 days`: run 14 audible failure toys and read full omni architectures |
| **Track 2 · Voice Agent & Serving Engineering** | Backend, RTC, text-LLM-to-speech, edge engineers | `00a` → acoustic section of [Ch 0](00_math-foundations.md) → [Ch 1](01_problem-definition.md) → [Ch 3](03_neural-codecs-tokenizers.md) (OLA/bitrate) → [Ch 9–10](09_full-duplex-dialogue.md) (duplex/AEC/cost) → [Ch 14](14_streaming-serving-edge.md) (serving/quant) → [§22.3](#sec-22-3) triage tree → [`workshops/01..04/`](../workshops/README_EN.md) & [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-01) | Full discrete diffusion & RL proofs; large-scale data crawling | `1–3 weeks`: ship sub-400 ms WebRTC Voice Agent, mixed quantization & on-call triage |
| **Track 3 · Research & Frontier Deep Dive** | Graduate students, speech & omni researchers | Full spine [Ch 0–16](00_math-foundations.md) (including [Ch 11–13](11_data-engineering-and-multimodal-pretraining.md) data, SFT & audio RL) → frontier [Ch 17–20](17_continuous-and-diffusion-audio-lm.md) (diffusion, arrays, embodied, clinical) → [App C](23_appendix-advanced-math.md) Gate-3 proofs → [HB-01–HB-06](../codes/chapters/ch00/research_en/README.md) | Pick one focus area inside Ch 17–20 on first pass | `6–12 weeks`: bridge Gate-3 proofs to multi-GPU `ms-swift` / `verl-omni` runs |

> **Four Traps for Text-Only LLM Engineers Moving to Speech**: (1) **Normalization phantoms**—different ASR normalizers swing WER wildly while clean WER hides tone and emotion collapse (`E21-15`, Ch 15). (2) **Window-inflated RTF**—streaming $\mathrm{RTF}$ must divide by new hop $D_{\mathrm{hop}}$, never overlapping window $D_{\mathrm{win}}$ (`E21-08`). (3) **Frame-rate KV explosion**—a 15-minute `50 Hz` dialogue takes `5.49 GiB` per stream (`E22-06`). (4) **Voice tax and forgetting**—audio SFT without `15%–50%` text replay or backbone decoupling degrades text reasoning (Ch 11–12).

<a name="sec-22-1-1"></a>

### 22.1.1 Unified Semantic CLI `scripts/omni_lab.py`

Regardless of how underlying legacy package numbers map to chapters, run all study checks, audible toys, student fill-ins, and triage cards through `scripts/omni_lab.py` (installed as `omni-lab`):

```bash
.venv/bin/python scripts/omni_lab.py doctor               # 10 s check of Python/NumPy, master WAVs & 14 micro-toys
.venv/bin/python scripts/omni_lab.py toy 02               # Run single-file audible collapse toy (01..14; --in WAV / --student)
.venv/bin/python scripts/omni_lab.py check --progress     # Track student TODO progress (or check E22-09 / ch14)
.venv/bin/python scripts/omni_lab.py workshop smoke       # Zero-GPU smoke test across all 20 checks in workshops/01..04
.venv/bin/python scripts/omni_lab.py run C01 --trace      # Run on-call triage card C01..C08 (or run E22-09 --trace)
.venv/bin/python scripts/omni_lab.py audio ch09 --lang en # Print blind-listening guide (use `labs` for all 17 interactive tools)
```

<a name="sec-22-1-2"></a>

### 22.1.2 Six Oral Gate Self-Checks

Before moving to the next gate, close the book and answer these six questions aloud before expanding the key:

1. **Gate 1A→1B**: Why does 16 kHz sampling alias a 10 kHz tone to 6 kHz, and why must `float16` softmax subtract the max logit?
2. **Gate 1B→2a**: Verify by hand that 32 layers, 8 KV heads, head dim 128, and FP16 consume `128 KiB` per token. Why does pure-text 3D TMRoPE collapse to 1D RoPE?
3. **Gate 2a→2b**: Why does even-level FSQ `[4,4,4,4]` lose `68.36%` of its vocabulary without pre-shifting? Why does Mimi split semantic and acoustic codebooks?
4. **Gate 2b→Core**: Distinguish 3-frame CTC collapse of `a ∅ a` vs. `a a`, and compute OT-CFM extrapolation at $w_{\mathrm{cfg}}=1$ vs. $2$.
5. **Part II→Part III**: Why does a WER-only reward create robotic speech? Why does a full-duplex FSM need both `WAIT` and `DUAL` states?
6. **Part III→Production**: Why is single-stream H100 decode compute utilization `< 0.5%`, and why can 6-bit quantization keep translation flat while hurting emotion?

<details>
<summary>Reference answers for the six oral gate checks (click to expand)</summary>

1. At 16 kHz, Nyquist is 8 kHz, so 10 kHz folds to $|10-16|=6\ \mathrm{kHz}$. `float16` overflows above $65{,}504$ ($\ln 65504\approx 11.09$), so max subtraction prevents `inf` (`E21-01`).
2. Two tensors (K and V) at 2 bytes each give $2\times 32\times 8\times 128\times 2 = 128\ \mathrm{KiB}$ per token. Pure-text triples $(t,t,t)$ advance identically across all three axes, collapsing to 1D RoPE.
3. With $L=4$ and half-width $1.5$, unshifted rounding covers only 3 bins, leaving $1-(3/4)^4=68.36\%$ dead codes (`E21-04`). Split-RVQ isolates gradients so acoustic fidelity does not crowd out semantics.
4. CTC merges adjacent repeats before deleting $\varnothing$, so `a ∅ a` yields `"aa"` while `a a` yields `"a"` (`E21-11`). Setting $w_{\mathrm{cfg}}=2$ adds one extra conditional-minus-unconditional vector step.
5. A WER-only reward invites Goodhart hacking that slows speech and flattens prosody (`E22-08`). `WAIT` absorbs thinking pauses while `DUAL` filters short backchannels to prevent false interruptions.
6. Single-stream decode moves all weights for one token, yielding arithmetic intensity $<1\ \mathrm{FLOP/B}\ll 295\ \mathrm{FLOP/B}$. Low-bit noise erases subtle high-frequency prosody cues and creates a lexical blindspot (Red Line 4).

</details>

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en&embed=1" data-sim-title="Lab 5 Micro-Simulator: GRPO/GSPO Routing Variance, DiffRO Temperature & WER-Prosody Alignment">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 5 GRPO/GSPO Zero-Variance Collapse & Single-WER Hacking
      <span class="sim-embed-sub">Explore difficulty-skew collapse rates and single-metric reward-hacking scissors from Ch 13 and triage card C04</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-22-2"></a>

## 22.2 Single-Source Ecosystem Dashboard, Benchmarks & Reading List

> **Single-Source Migration**: Static 2020–2026 timelines, venue tables, benchmark lists, and the 37-paper reading table have moved to an interactive page auto-rendered from [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) and [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json), eliminating stale copies inside this appendix:
>
> - **Interactive model, benchmark, license, and 3-tier cost explorer**: Open the **[Ecosystem Dashboard (`ecosystem.html`)](../site_en/ecosystem.html#tab-wizard)**.
> - **Commercial license traffic lights & `L01`–`L29` four-layer audit**: Read **[Handbook 06 (`HB-06`)](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3)** and [Ch 15 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5).
> - **Five-paper starter set**: `HuBERT` (`2106.07447`), `FSQ` (`2309.15505`), `Mimi/Moshi` (`2410.00037`), `Qwen2.5-Omni` (`2503.20215`), and `Gander` (`2609.08977`). All 831 active bibliography titles are archived in [`reports/reference_titles.json`](../reports/reference_titles.json).

---

<a name="sec-22-3"></a>

## 22.3 Six-Layer Fault Triage Tree (Symptom → Root Cause → Probe → Fix)

A voice pipeline is a strict causal physical chain. **Distortions injected at Layer 1** (such as a broken echo reference or Bluetooth narrowband cutoff) always masquerade downstream as false VAD barge-ins, dropped ASR words, lower emotion scores, or hallucinated replies. When alerts spike, grab raw probe telemetry in 60 seconds with the quick card below, then walk **Fig. 141** from left to right.

#### First-Minute One-Line Local Probe Card

| Production Symptom | First Layer | First-Minute Local Command (Reproduce Probe & Threshold) | Red-Line Trigger |
|---|---|---|---|
| Self-barge-in within 200 ms, or muffled fricatives on BT/PSTN | **L1** | `.venv/bin/python scripts/omni_lab.py run C01 --trace` (check call sample rate via `ffprobe -show_streams call.wav`) | $\mathrm{ERLE}<10\ \mathrm{dB}$ or effective BW $\le 4\ \mathrm{kHz}$ |
| Flat Mandarin tones, or periodic streaming "click" pops | **L2** | `.venv/bin/python scripts/omni_lab.py run C02 --trace` (blind-listen via `omni_lab.py toy 02` / `toy 03`) | $f_0\ \mathrm{RMSE}>80\ \mathrm{cents}$ or $\mathrm{Click}_{\mathrm{dB}}>-30\ \mathrm{dB}$ |
| AV lip-sync drifts after 3 s, or 15 min calls lose coherence | **L3** | `.venv/bin/python scripts/omni_lab.py run C03 --trace` | Offset outside EBU R37 `[-60,+40] ms` or RoPE shift error |
| Longer CoT hurts accuracy, GRPO stalls, or TTS sounds robotic | **L4** | `.venv/bin/python scripts/omni_lab.py run C04 --trace` | Zero-var $>35\%$, $\alpha_{\mathrm{aud}}<15\%$, or WER down as MOS drops |
| Repeats unplayed lines after barge-in, stale tools leak, or `>1.3 s` stalls | **L5** | `.venv/bin/python scripts/omni_lab.py run C05,C06 --trace` | $\rho_{\mathrm{phantom}}>15\%$, stale tools $>0$, or $p95>800\ \mathrm{ms}$ |
| Offline RTF passes yet live queues grow, SER drops, or bills jump `5×` | **L6** | `.venv/bin/python scripts/omni_lab.py run C07,C08 --trace` | $\mathrm{RTF}_{\mathrm{hop}}\ge 1.0$, SER drop $>3\ \mathrm{pp}$, or cache $<40\%$ |

![Figure 141: Six-layer full-stack speech and omni voice-agent fault triage topology](../figures_en/fig141_concept_six_layer_triage_map.png)

**How to read Fig. 141 (Z-shaped six-layer flowchart)**: Walk the physical signal chain left to right, advancing only when each layer's **`Probe OK?`** diamond takes the green `Pass` branch and stopping immediately on red `Fail`. Follow the Z-path across the top row (`L1 Capture & AEC → L2 Front-End & Codec → L3 Backbone & TMRoPE`) and bottom row (`L4 Forgetting & RL → L5 Full-Duplex FSM → L6 Serving & Quantization`). Fig. 141, Fig. 84(a), [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py), and §22.3.2 share identical `L1–L6` layer names.

<a name="sec-22-3-1"></a>

### 22.3.1 Core Quantitative Triage Equations (Synced with Ch 18/19)

These eight equations define the numeric gates inside [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py):

**(1) Layer 1 echo self-trigger criterion and high-frequency fricative retention** (synced with Ch 10 §10.3.3 and Ch 18 §18.1):

$$P_{\mathrm{echo}} = P_{\mathrm{ref}}\,10^{-\mathrm{ERLE}_{\mathrm{dB}}/10} \ge \theta_{\mathrm{vad}}, \qquad \eta_{\mathrm{fric}}(f_c) = \frac{\sum_{f_k \in [f_1, f_2],\, f_k \le f_c} |X[k]|^2}{\sum_{f_k \in [f_1, f_2]} |X[k]|^2} \tag{22-1}$$

where $P_{\mathrm{ref}}$ is loudspeaker reference power, $\mathrm{ERLE}_{\mathrm{dB}}$ is echo suppression depth, $\theta_{\mathrm{vad}}$ is the VAD threshold, $[f_1,f_2]=[4.0,7.5]\ \mathrm{kHz}$ is the unvoiced fricative band, $f_c$ is channel cutoff, and $|X[k]|^2$ is bin power (at `3 dB` bypassed AEC, $P_{\mathrm{echo}}=0.5012$ exceeds threshold by `10×`; PSTN $f_c=3.4\ \mathrm{kHz}$ yields $\eta_{\mathrm{fric}}=0$).

**(2) Layer 2 tonal pitch cent error and streaming chunk-seam click level**:

$$\mathrm{RMSE}_{\mathrm{cents}} = \sqrt{\frac{1}{N}\sum_{t=1}^{N}\left(1200\log_2\frac{\hat{f}_0[t]}{f_0[t]}\right)^2}, \qquad \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}\!\big\lvert y[M] - y[M-1]\big\rvert \tag{22-2}$$

where $f_0[t],\hat{f}_0[t]$ are ground-truth and reconstructed pitch ($\mathrm{Hz}$), $N$ is voiced frame count, and $y[M],y[M-1]$ are adjacent samples across a chunk seam (a `1.70` phase flip spikes to `+4.61 dB`, whereas 10 ms complementary Hann OLA suppresses it to `-54.04 dB`).

**(3) Layer 3 3D TMRoPE integer truncation drift and unified AV sync convention** (synced with Ch 8 Eq. `8-7` and Ch 19 Eq. `19-4`):

$$\Delta t_{\mathrm{skew}}(k) = \big\lvert k\cdot 500 - k\cdot \lfloor 500 / 40 \rfloor \cdot 40 \big\rvert = 20\,k\ \mathrm{ms} \tag{22-3}$$

where $k\in\mathbb{Z}_{\ge 0}$ indexes 2 fps video frames on a $40\ \mathrm{ms}$ TMRoPE wall clock (frame 9 at 5 s drifts by `180 ms`, triple the `60 ms` EBU R37 half-window). Throughout the book, audio lead is $\Delta_{\mathrm{AV}}=\Delta_{\mathrm{sync}}=t_{\mathrm{vid}}-t_{\mathrm{aud}}$ (ITU-R BT.1359 `[-125,+45] ms`, EBU R37 `[-60,+40] ms`), and cross-correlation lag is $\tau_{\mathrm{lag}}=-\Delta_{\mathrm{AV}}$.

**(4) Layer 4 GRPO zero-variance collapse rate and Audio-CoT attention dilution**:

$$P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad \alpha_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{N_{\mathrm{aud}}}{N_{\mathrm{aud}} + L_{\mathrm{cot}}} \tag{22-4}$$

where $p$ is single-sample pass rate, $G$ is group size, $N_{\mathrm{aud}}$ is audio token count, $L_{\mathrm{cot}}$ is chain-of-thought length, and $\alpha_{\mathrm{aud}}$ is equal-weight audio share (at $G=8,p=0.95$, collapse hits `66.34%`; at $N_{\mathrm{aud}}=100,L_{\mathrm{cot}}=900$, $\alpha_{\mathrm{aud}}$ drops to `10.00%`).

**(5) Layer 5 faster-than-real-time phantom text ratio and task generation fencing**:

$$\begin{aligned}
\rho_{\mathrm{phantom}} &= \frac{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}} - t_{\mathrm{barge}}}{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}}} = 1 - \mathrm{RTF}_{\mathrm{tts}}, \\
\mathrm{Accept}(e) &\iff \bigl(\sigma_j \neq \mathrm{cancelled}\bigr) \land \Bigl(\bigl(b_{\mathrm{fork}} = 1\bigr) \lor \bigl(r = g_j\bigr)\Bigr)
\end{aligned} \tag{22-5}$$

where $\mathrm{RTF}_{\mathrm{tts}}<1$ is streaming TTS real-time factor, $t_{\mathrm{barge}}$ is barge-in time, and event $e=(j,r,b_{\mathrm{fork}})$ carries task state $\sigma_j$, read-only bypass flag $b_{\mathrm{fork}}$, callback epoch $r$, and ledger epoch $g_j$ ($\mathrm{RTF}_{\mathrm{tts}}=0.15$ leaves `85%` unplayed phantom text).

**(6) Layer 5 serial multi-stage V2V variance decomposition** (sum independent stage latencies $L_{\mathrm{V2V}}=\sum_{m=1}^{M_{\mathrm{hop}}} L_m$ before taking quantiles):

$$\operatorname{Var}(L_{\mathrm{V2V}}) = \sum_{m=1}^{M_{\mathrm{hop}}}\operatorname{Var}(L_m), \qquad s_m^{\mathrm{var}} = \frac{\operatorname{Var}(L_m)}{\operatorname{Var}(L_{\mathrm{V2V}})} \tag{22-6}$$

where $L_m$ is stage-$m$ latency, $M_{\mathrm{hop}}$ is serial stage count (`5` for cascade), and $s_m^{\mathrm{var}}$ is stage-$m$ variance share (in `E22-10`, cascade $p95=1{,}297.0\ \mathrm{ms}$ is `46.9%` LLM and `35.6%` VAD, totaling `82.5%`).

**(7) Layer 6 quadratic $O(K^2)$ billing under prefix-cache invalidation**:

$$\begin{aligned}
C_{\mathrm{miss}} &= \frac{K(K+1)}{2}\,\Delta N\, p_{\mathrm{in}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}, \\
C_{\mathrm{hit}} &= K\,\Delta N\, p_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta N\, p_{\mathrm{cache}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}
\end{aligned} \tag{22-7}$$

where $K$ is turn count, $\Delta N,N_{\mathrm{out}}$ are added input and output tokens per turn, and $p_{\mathrm{in}},p_{\mathrm{cache}},p_{\mathrm{out}}$ are fresh-input, cached-input, and output unit prices (20 turns of cache misses inflate per-minute cost by `5.89×`).

**(8) Layer 6 commercial API vs. self-hosted GPU monthly break-even volume**:

$$M^* = \frac{F_{\mathrm{mo}}}{c_{\mathrm{api}} - c_{\mathrm{self}}}\quad (\mathrm{min/month}) \tag{22-8}$$

where $F_{\mathrm{mo}}$ is monthly fixed GPU depreciation and MLOps payroll, and $c_{\mathrm{api}},c_{\mathrm{self}}$ are commercial API and self-hosted marginal per-minute costs (e.g., $18{,}000/(0.045-0.005)=450{,}000\ \mathrm{min/month}$).

![Figure 84: Six-layer voice-agent fault attribution latency budget and variance decomposition](../figures_en/fig84_appb_fault_triage_latency_budget.png)

**How to read Fig. 84**: Start with heatmap `(a)` to isolate the upstream layer ("self-barge-in echo" scores `0.95` at `L1` vs. `0.75` at `L5`, so fix echo before tuning FSM thresholds). Next, read the rust-red cascade bar in `(b)` (`82.5%` of total variance comes from LLM first-chunk and silence VAD). Finally, avoid misreading the teal `72.8%` bar: full-duplex compresses $p95$ down to `363.3 ms` and shrinks total variance by over an order of magnitude, leaving unchanged network jitter as the largest residual share.

| Book V2V Benchmark Scenario | Chapters & Experiments | Representative Latency | Modeling Assumption & Scope |
|---|---|---|---|
| **Scenario 1: Five-stage didactic sum** | [Quickstart](00a_quickstart.md), [Ch 1](01_problem-definition.md) | Cascade `1,150 ms` vs. full-duplex `320 ms` | Static sum without overlap for architecture intuition |
| **Scenario 2: Eight-hop serial simulation** | [Ch 10](10_voice-agent-engineering.md) `E10-01/02` | Sum of stage medians `785.0 ms` | 6,000-trial simulation: `p50=802.8 ms`, `p95=927.6 ms` |
| **Scenario 3: Heavy-tail triage model** | App B `E22-10`, `cascade_triage.py` | Cascade `p50/p95 = 1025.7/1297.0 ms`; duplex `322.8/363.3 ms` | Lognormal heavy tails (sum of cascade medians `1001.8 ms`) |

<a name="sec-22-3-2"></a>

### 22.3.2 Master Six-Layer Production Fault Table (24 Recurring Failure Modes)

#### Layer 1: Acoustics, Client Capture, Echo Cancellation & Transport Bandwidth

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| Web client self-interrupts within 200 ms | Chromium Bug 687574: WebAudio direct to `destination` bypasses AEC | Compute stereo $\mathrm{ERLE}_{\mathrm{dB}}$ (healthy `> 20 dB`, bypass `< 5 dB`) | Route via `MediaStreamAudioDestinationNode` to a DOM `<audio>` tag |
| Bluetooth headset tanks ASR; /s, f, sh/ vanish | Bidirectional mic triggers HFP/SCO (`8 kHz` CVSD / `16 kHz` mSBC + 150 ms lag) | Check `AudioTrackSettings` sample rate & energy above 3.4 kHz | Switch to built-in mic + A2DP, or fine-tune on 8 kHz narrowband |
| PSTN calls hurt digits, names, and emotion | G.711 band-limits to $300\text{–}3400\ \mathrm{Hz}$, clipping fricatives & harmonics | Measure 4–7.5 kHz retention $\eta_{\mathrm{fric}}$ (PSTN `= 0.0`) | Add 8 kHz bandpass & $\mu$-law augmentation; enable hotwords & confirmation |
| iOS Safari main-thread jank causes crackling | Legacy `ScriptProcessorNode` or missing `voiceChat` audio mode | Measure callback jitter (`> 30 ms`) and underrun counters | Move to `AudioWorklet` + lock-free ring buffer; enable `AVAudioSession` voiceChat |

#### Layer 2: Acoustic Front-End, Neural Codecs & Streaming Vocoders

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| Clean ASR/classification collapses after encoder swap | HTK vs. Slaney Mel mismatch, or tiny silence floor $\varepsilon$ skewing CMVN | Run `E21-02/03` to check feature MAE & low $F_1$ shift | Lock upstream Mel scale, area normalization, and `max(E, 1e-5)` floor |
| Clear Mandarin words but flat, swapped tones | Ultra-low-bitrate single-codebook semantic tokenizer erases $f_0$ | Run 4-tone probe for $\mathrm{RMSE}_{\mathrm{cents}}$ (collapse `> 200 cents`) | Add acoustic RVQ depth, use Split-RVQ, or condition explicitly on $f_0$ (Ch 3 §3.3.4) |
| Streaming audio clicks every 80 ms | Stateless chunked vocoder concatenated without state or overlap | Measure seam first difference $\mathrm{Click}_{\mathrm{dB}}$ (unbuffered `> 0 dB`) | Keep causal conv ring buffers and apply 10–20 ms complementary Hann OLA |
| Codec quality stalls with metallic ringing | VQ dead codes `> 60%`, unshifted even FSQ, or non-integer kernel/stride | Check active codebook rate (`E21-04`) and high-freq spectral spikes | Enable EMA dead-code reset / pre-shifted FSQ; set kernel to integer multiple of stride |

#### Layer 3: Omni LLM Backbone, Multi-Stream Scheduling, KV Cache & TMRoPE

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| AV lip-sync and descriptions drift after 3 s | 3D TMRoPE integer floor truncation (2 fps uses 12 ticks instead of 12.5) | Check 5 s+ skew $\Delta t_{\mathrm{skew}}$ against `[-60,+40] ms` | Quantize shared wall clock with `round(t_ms / 40)` and verify timestamps end-to-end |
| Calls slow down, lose coherence, or OOM at 10–15 min | 50 Hz dual-stream KV bloat (`> 5 GiB` at 15 min) or missing RoPE suffix shift | Check KV bytes and post-eviction lag dot-product invariance (`E22-06`) | Use 12.5 Hz codec + FP8 KV; apply RoPE suffix shift on sliding-window eviction |
| Wiring Mimi to custom multi-stream LM outputs noise | `reshape` shreds `(B,Q,T)` vs. `(B,T,Q)`, or delay offsets mismatch | Single-frame sine loopback (`E21-05`) to check decode SNR | Force `np.swapaxes(codes, 1, 2)` everywhere and assert codebook/time axes |
| Edge 32k long-audio recall fails | Stale `rope_theta` $10^4$ instead of $10^6$, or GQA expanded with `tile` | Run `E21-13` long-lag dot product and `E21-14` GQA unit test | Load `rope_theta` from config and expand KV heads with `repeat` |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en&embed=1" data-sim-title="Lab 4 Micro-Simulator: Five-Stage Cascade vs. Full-Duplex Tail Latency & Barge-In Rollback">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 4 Five-Stage V2V Tail Latency & Barge-In Rollback Lab
      <span class="sim-embed-sub">Compare cascade vs. full-duplex p95 latency, sweep TTS RTF to measure phantom context, and test generation fencing with cards C05/C06</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

#### Layer 4: Pretraining Forgetting, Audio Alignment, RL & Hallucination Pathology

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| Dictation works, but spoken math accuracy drops sharply | Continued pretraining lacks text replay, triggering forgetting and voice tax | Compare text vs. spoken accuracy on identical prompts | Mix `~50%` text replay, use MoLoRA on frozen text paths, or decouple Thinker–Talker |
| Longer CoT lowers MMAU/MMAR accuracy | Audio-CoT inverse scaling: text reasoning dilutes audio attention | Measure $\alpha_{\mathrm{aud}}$ and causal patching across CoT lengths (Ch 7) | Cap thinking budget and distill acoustically grounded chains with MGRD |
| Online audio GRPO stalls or sparse MoE diverges | Skewed difficulty causes zero-variance groups; MoE routing blows up ratios | Monitor zero-variance share, token-ratio spikes, and clip fraction | Filter to $0.15 < p < 0.85$ with continuous rewards; switch MoE to sequence-level GSPO |
| TTS RL lowers WER yet speech sounds robotic | Single-WER reward hacking slows pacing and flattens intonation for ASR | Plot WER vs. blind MOS / emotion scissors (`E22-08`) | Use multi-objective prosody/speaker/emotion rewards and tighter KL to $\pi_{\mathrm{ref}}$ |

#### Layer 5: Full-Duplex FSM, Barge-In Rollback, Async Tools & Transport

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| Cuts user off on 300 ms pauses, or stops on "uh-huh" | Energy-only 2-state VAD lacks `WAIT` pause buffer and `DUAL` backchannel state | Measure `Pause TOR` and `BC False Interruption Rate` | Upgrade to 5-state duplex FSM + semantic EOT (`Smart-Turn`) and $K_{\mathrm{int}}\ge 2$ frames |
| After barge-in, agent insists it finished point 3 | Faster-than-real-time TTS (`RTF=0.15`) leaves `85%` unplayed phantom text | Diff server history vs. client played-ms stamp for $\rho_{\mathrm{phantom}}$ | Call `conversation.item.truncate` at client played-ms and flush playback queue |
| 3 s after switching to Wednesday flight, Tuesday returns | Async slow tool callback lacks generation fencing and pollutes new turn | Compare callback epoch against latest user-pivot epoch | Add `TaskLedger` fence: bump $g_j\leftarrow g_j+1$ on pivot and drop $r\ne g_j$ |
| Every stage looks fast, yet turns stall `> 1.3 s` | Serial right-skewed stages inflate $p95/p99$; packet loss lacks PLC | Trace stereo OTel spans and decompose variance via Eq. `(22-6)` | Attack top-2 variance drivers (LLM chunking & VAD wait) via EOT or native duplex |

#### Layer 6: Streaming Serving, Heterogeneous Quantization, Edge & Economics

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| Offline `RTF=0.31`, yet live streams accumulate lag | Divided by overlapping window (`E21-08`), or decode hits HBM bandwidth wall | Recompute hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$; check HBM util & CUDA Graph | Decouple Thinker–Talker, partition SMs, enable CUDA Graph, FP8 & 12.5 Hz codec |
| 6/4-bit quant keeps translation flat yet drops emotion | Violates heterogeneous rule: 6-bit `-3.71 pp` blindspot & INT4 vocoder cliff | Run emotion & 4–7 kHz fricative probes (Red Line 4); check Hessian | LLM FP8/INT8, encoder FP16/W4A8, vocoder final two layers locked FP16/FP32 |
| Long-call commercial Realtime API bills jump `5–6×` | Per-turn timestamps or changing tools bust prefix cache (`O(K^2)` billing) | Audit `cached_tokens` hit rate and per-turn input growth | Freeze static prompt prefix, move dynamic state to tail, or compress window |
| Self-hosted H100 cluster costs more than API | Fixed depreciation and MLOps payroll overlooked below break-even $M^*$ | Plug into Eq. `(22-8)`: typical `347k–1,119k min/mo` (`h_ha_0` lower bound `278k–1,071k`) | Stay on cache-friendly API below $M^*$; migrate to `vLLM-Omni / VoxServe` above $M^*$ |

<a name="sec-22-3-3"></a>

### 22.3.3 Four-Step On-Call Protocol & Upstream Preemption Gates

When multiple linked alarms fire together, follow the four-step rule where **`L1` strictly hard-preempts `L2–L6`**, and clean-`L1` faults rank across `L2–L6` by normalized severity:

1. **Lock L1**: Grab 30 s stereo audio at the edge gateway for $\mathrm{ERLE}_{\mathrm{dB}}$ and bandwidth cutoff. If $\mathrm{ERLE}<10\ \mathrm{dB}$ or bandwidth $\le 4\ \mathrm{kHz}$, halt downstream tuning and fix physical capture first.
2. **Lock L2–L3**: Bypass the LLM with a minimal loopback probe to verify Mel MAE, 4-tone $\mathrm{RMSE}_{\mathrm{cents}}$, $\mathrm{Click}_{\mathrm{dB}}$, axis SNR, and RoPE shift error.
3. **Lock L4–L5**: Decompose per-call OTel spans via Eq. `(22-6)`, and verify client played-ms truncation ($\rho_{\mathrm{phantom}}$) and tool callback epoch $r=g_j$.
4. **Lock L6**: Recompute hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ and $C_{\max}$, gate quantization on emotion and fricative probes, and track `cached_tokens` against $O(K^2)$ misses.

| Layer | `cascade_triage.py` Production Alert Trigger | Launch Release Gate | Arbitration & Probe Scope |
|---|---|---|---|
| **L1** | $\mathrm{ERLE} < 10\ \mathrm{dB}$ or effective BW $\le 4.0\ \mathrm{kHz}$ | $\mathrm{ERLE} \ge 20\ \mathrm{dB}$ & intact fricatives | Strictly hard-preempts `L2–L6` |
| **L2** | $\mathrm{Click}_{\mathrm{dB}} > -30\ \mathrm{dB}$ or $f_0$ err $> 80\ \mathrm{cents}$ | Zero clicks & $f_0 < 50\ \mathrm{cents}$ | Ranked in `L2–L6` by severity; `>200` severe collapse |
| **L3** | AV offset outside `[-60, +40] ms`; KV `> 0.85` or RoPE error | Inside EBU R37 & near-zero lag error | Ranked in `L2–L6` by severity |
| **L4** | GRPO zero-var `> 0.35`; $\Delta\mathrm{WER} < -3\ \mathrm{pp}$ & MOS drop `> 0.35` | Text drop $\le 1.5\ \mathrm{pp}$ & blind test pass | Audio-CoT $\alpha_{\mathrm{aud}} < 0.05$ offline `L4` probe |
| **L5** | Phantom `> 0.15` or stale tools `> 0`; false barge-in `> 25%`; $p95 > 800\ \mathrm{ms}$ | Leaks `= 0`; false barge-in `< 5%`; $p95 \le 400\ \mathrm{ms}$ | Ranked in `L2–L6` by severity |
| **L6** | $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$; SER drop `> 3 pp` & $\lvert\Delta\mathrm{WER}\rvert<1.5$; cache `< 40%` & `> 0.12 USD/min` | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$; SER drop $\le 1.5\ \mathrm{pp}$; cache $\ge 80\%$ | Ranked in `L2–L6` by severity |

#### Case-10 Part 2: Four Production Multi-Red-Light Triage Playbooks

Continuing from [Appendix A §21.2.3 (Nine-Stage Tensor Shape Trace)](21_appendix-symbols-math.md#sec-21-2-3), the four playbooks below cover concurrent multi-alarm incidents across `L1`, `L2–L3`, `L5`, and `L6`. Each playbook follows **Active Alarms → Three-Step Probe Commands → Root-Cause Equations & Diagrams → Closed-Loop Fix**.

##### Playbook 1 (L1 Preemption): Bluetooth HFP 3.4 kHz Cutoff + WebRTC AEC Bug 687574

- **Active alarms**: A web support agent on Bluetooth headsets trips four alarms at once: `60%` self-barge-in, ASR transcribing agent lines, severe `/s, f, sh/` fricative errors, and `> 1.5 s` lag.
- **Three-step probe commands**: (1) Run `omni_lab.py run C01 --trace` for L1 baseline triage; (2) run `ffprobe -v error -show_entries stream=sample_rate,channels edge.wav` to verify edge capture rate; (3) run `omni_lab.py run E22-01,E22-02 --trace` to measure $\mathrm{ERLE}_{\mathrm{dB}}$ and fricative retention $\eta_{\mathrm{fric}}$.
- **Root-cause equations & diagrams**: Following **Fig. 141** for strict L1 preemption (linked to **Fig. 84(a)** and Ch 10 §10.3.3), Eq. `(22-1)` yields $\mathrm{ERLE} = 3\ \mathrm{dB} < 10\ \mathrm{dB}$. Direct WebAudio routing to `audioContext.destination` hits Chromium Bug 687574 and bypasses AEC3, pushing echo `10×` above VAD threshold while Bluetooth HFP (`8 kHz`, $f_c = 3.4\ \mathrm{kHz}$) zeroes $\eta_{\mathrm{fric}}$ and adds `150 ms` lag.
- **Closed-loop fix**: Route playback via `MediaStreamAudioDestinationNode` into a DOM `<audio>` tag per [HB-04 §7.3](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-7-3) so ERLE rebounds to `24 dB`. When HFP is detected, fall back to built-in mic plus A2DP and add `8 kHz` augmentation; all four alarms clear together. Audition the AEC-bypass self-interrupt loop in [`duplex_echo_self_interrupt_stereo.wav`](../assets/audio/v2/scenes/duplex_echo_self_interrupt_stereo.wav) and the narrowband HFP collapse in [`ch12_bluetooth_hfp_cvsd_8k.wav`](../codes/chapters/ch12/audio/ch12_bluetooth_hfp_cvsd_8k.wav).

##### Playbook 2 (L2–L3): Mimi/Moshi `N9` Axis Mismatch + One-Sided Normalization Phantom WER

- **Active alarms**: Wiring `12.5 Hz` Mimi into a custom Moshi backbone produces noise-like speech. Meanwhile, regression reports a `12 pp` Chinese WER drop alongside a `+68 pp` English WER spike.
- **Three-step probe commands**: (1) Run `omni_lab.py run E21-05 --trace` for the $T=Q$ sine loopback check against `reshape` corruption; (2) run `omni_lab.py run E21-15 --trace` to audit one-sided vs. symmetric text normalization; (3) run `omni_lab.py run C02,C03 --trace` and cross-check [HB-01 §2.3](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-2-3).
- **Root-cause equations & diagrams**: Checking stage `5→6` in [Appendix A §21.2.3](21_appendix-symbols-math.md#sec-21-2-3) and **Fig. 140**, Mimi emits `(B, Q, T)` while Moshi expects `(B, T, Q)`. Glue code called `reshape`, which passed a `0.64 s` ($T=Q=8$) smoke test at `(1, 8, 8)` before shredding codebooks in production; evaluation also normalized only references, creating Ch 15 §15.3.1 phantom WER.
- **Closed-loop fix**: Enforce `np.swapaxes(codes, 1, 2)` at the bridge and gate CI with a square $T=Q$ unit test. Lock symmetric idempotent normalization across reference and hypothesis and report raw plus normalized WER; waveform SNR and metrics recover cleanly. Audition multi-stream axis/frame misalignment vs. aligned baseline in [`ch04_multistream_misaligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_misaligned.wav) vs. [`ch04_multistream_aligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_aligned.wav).

##### Playbook 3 (L5): Full-Duplex Phantom Context + Async MCP `turn_id` Callback Race

- **Active alarms**: The user barges in and pivots to "check Wednesday non-stop flights." Three seconds later, the agent insists it finished "policy item three" and reads back stale "Tuesday layover flights" (dual L5 alarms).
- **Three-step probe commands**: (1) Run `omni_lab.py run C05,C06 --trace` for L5 phantom and epoch triage; (2) run `omni_lab.py run E22-09 --trace` to compute $\rho_{\mathrm{phantom}}$; (3) run `omni_lab.py workshop smoke` to verify [HB-07 Workshop 1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-01) `GenerationFence` and rollback controls.
- **Root-cause equations & diagrams**: Tracing L5 in **Fig. 141** (linked to **Lab 4** and [HB-04 §4.2](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-4-2)), Eq. `(22-5)` shows faster-than-real-time TTS (`RTF=0.15`) creates $\rho_{\mathrm{phantom}} = 85\%$ unplayed phantom text. The late async MCP callback also skipped $\mathrm{Accept}(e)$, letting a stale `turn_id` ($r < g_j$) inject cancelled results into the active turn.
- **Closed-loop fix**: On barge-in, flush the client playback queue, send client played-ms timestamps, and execute server-side `conversation.item.truncate`. Increment $g_j \leftarrow g_j + 1$ in `TaskLedger` on every pivot and drop $r \neq g_j$; five-turn pivot tests confirm zero leaks. Audition stereo barge-in yield timing in [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav).

##### Playbook 4 (L6): Long-Audio Prefill Head-of-Line Blocking + Full-INT4 Vocoder Fricative Buzz

- **Active alarms**: Offline evaluation passes with `RTF = 0.31` and flat WER, yet live concurrent streams accumulate linear lag. Users also report dry prosody with high-frequency metallic buzz on fricatives.
- **Three-step probe commands**: (1) Run `omni_lab.py run C07,C08 --trace` for L6 serving and quantization attribution; (2) run `omni_lab.py run E21-08,E22-11 --trace` to recompute $\mathrm{RTF}_{\mathrm{hop}}$ and check the INT4 vocoder cliff; (3) run `omni_lab.py toy 08` with **Lab 6** and [HB-04 §5.2](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5-2) for blind listening verification.
- **Root-cause equations & diagrams**: Following L6 in **Fig. 141**, dividing by the `320 ms` window violated [Appendix A Eq. `(21-5)`](21_appendix-symbols-math.md#sec-21-2-2) and hid true $\mathrm{RTF}_{\mathrm{hop}} = 1.24 > 1.0$. Long-audio Prefill blocked short Decode steps, inflating $c_s^2$ and triggering [Appendix C Eq. `(23-47)`](23_appendix-advanced-math.md#sec-23-5) Kingman tail latency, while full-INT4 vocoder quantization broke [Appendix C Eq. `(23-59)`](23_appendix-advanced-math.md#sec-23-6) and caused `4–7 kHz` buzz.
- **Closed-loop fix**: Enable Thinker–Talker decoupling, chunked Prefill, and CUDA Graphs per [HB-04 §5.1](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5-1) to push $\mathrm{RTF}_{\mathrm{hop}} < 0.70$. Apply heterogeneous quantization (LLM FP8/W4A16, encoder INT8, final two vocoder layers FP16/FP32); a 10-minute load test clears both backlog and metallic buzz. Audition full-INT4 vocoder metallic buzz vs. mixed-precision protection in [`ch13_vocoder_full_int4_buzz.wav`](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) vs. [`ch13_vocoder_mixed_int8_fp32tail.wav`](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav).

---

<a name="sec-22-4"></a>

## 22.4 Cross-Chapter Diagnostic Workbook (Standalone Volume III)

> To keep this pocket card focused without spoiling solutions inline, all **12 zero-GPU exercises (`E22-01–E22-12`)** live in Volume III.
>
- **Open full workbook & solutions**: [Appendix B: Study Paths, Field Map, Fault Triage & Projects Workbook (12 exercises)](../exercises_en/ex22_appendix-guide.md)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E22-01` or `check appendix_b`
