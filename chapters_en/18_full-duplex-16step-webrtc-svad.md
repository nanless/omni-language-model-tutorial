# Chapter 18 · Full-Duplex Real-Time Interaction Foundations: The 16-Step Mic-to-Ear Chain, WebRTC/AEC3, and Turn Projection

🌐 [简体中文](../chapters/18_full-duplex-16step-webrtc-svad.md) ｜ **English**

> **Vol.3 Foundation Role and Reading Roadmap**: Chapter 17 brought one-way streaming speech output down into the `100–150 ms` regime. Yet the moment a user takes off headphones to use a speakerphone, murmurs `"mm-hmm"` mid-sentence, or barges in to change instructions, a one-way pipeline collapses under echo self-interruption, wireless packet blackouts, and turn-ownership collisions. This chapter builds the physical, transport, and endpointing foundation along a **"Mic-to-Ear" 16-step millisecond chain**. We cover **4-step speakerphone triage and three P0 black boxes (§18.1), WebRTC AEC3 PBFDAF with Geigel double-talk freezing (§18.2), accurate TCP blackouts vs. the four-role WebRTC map and optional SIP/PSTN (§18.3), acoustic VAD, 256-state VAP, and multimodal sVAD (§18.4), and a `2.40 s` duplex microscope with 10 stereo clips (§18.5)**.
>
> - **Dual-Track Routing (`Skip-to-Delta`)**: Engineers already experienced in WebRTC media stacks and real-time audio clients can skim the four-role WebRTC map in `§18.3.2` and skip the `[Engineering Elective]` SIP/PSTN section `§18.3.3`, focusing on the three P0 black boxes in `§18.1.3`, double-talk freezing in `§18.2.3`, and VAP/sVAD turn projection in `§18.4`. Speech and LLM researchers should read `§18.1–§18.4` sequentially, consulting `§18.3.3` only when integrating carrier hotlines.
> - **Prerequisite Self-Check (3 Questions)**: (1) Why does a `62.5 ppm` dual-oscillator drift between a laptop speaker and USB microphone break linear echo cancellation within 3 minutes ([Vol.1 Chapter 2 §2.2](02_audio-io-physics-classical-features.md))? (2) How does a Schmitt dual-threshold acoustic VAD work ([Vol.1 Chapter 3](03_front-end-enhancement-aec-kws-vad.md))? (3) What four stages compose streaming speech TTFA ([Chapter 17 §17.4.3](17_pluggable-speech-output-codecs.md#sec-17-4-3))?
> - **Time Budget**: Self-interruption triage and 16-step ledger **25 min** | Full mechanisms and hand checks **75 min** | Running `G26` / `G27`, `toy07`, 10 stereo listening clips, and Lab 4 / Sim-18 **35 min**.
> - **Cross-Chapter Baton**: Chapter 17 solved how to speak Thinker decisions aloud with low latency and zero Speech Tax. This chapter builds the shared acoustic echo cancellation, loss-resilient transport, semantic endpointing, and evaluation coordinate system needed whenever both sides speak concurrently; the next two chapters dissect every native dual-stream, single-stream TDM, frozen-bypass model, and production cascade framework under this unified ruler.
> - **Kernels and Interactive Workbench**: Two pure-NumPy kernels—[`g26_pbfdaf_aec_dtd.py`](../codes/kernels/g26_pbfdaf_aec_dtd.py) and [`g27_vap_turn_projection.py`](../codes/kernels/g27_vap_turn_projection.py)—paired with [`toy07_duplex_collision.py`](../codes/toys/toy07_duplex_collision.py), [Lab 4: Full-Duplex Barge-In and V2V Latency Waterfall Workbench](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), [Sim-18: Full-Duplex Timeline Microscope](../assets/readme/lab/sim18_duplex_timeline_microscope.html?lang=en), and 10 stereo real recordings (`rb_t6_01..10`).

> **Minimal Operational Metrics Box (full protocols and four audio evaluation rules live in the Vol.5 evaluation chapter)**
>
> - **Echo Cancellation and Stability Accounting**: **Echo Return Loss Enhancement (ERLE)** is defined as $10\log_{10}\!\big(\mathbb{E}[y_{\mathrm{echo}}^2] / \mathbb{E}[(y_{\mathrm{echo}} - \hat{y}_{\mathrm{echo}})^2]\big)$ (`dB`, higher is cleaner). During double-talk, evaluate ERLE on the true echo component alone so near-end speech cannot mask filter divergence.
> - **Four Full-Duplex Conversational Etiquette Metrics**: Pause restraint tracks **Pause Takeover Rate ($\mathrm{Pause\ TOR}\ \downarrow$)**; backchannel tolerance tracks **Backchannel False-Stop Rate ($\mathrm{BC\ TOR}\ \downarrow$)** and **Resumption Rate ($\mathrm{BC\ Resumption}\ \uparrow$)**; smooth handover tracks **Smooth Turn TOR ($\uparrow$)** and **Turn Gap ($\Delta_{\mathrm{turn}}\ \downarrow$)**; barge-in tracks **Interruption TOR ($\uparrow$)**, **Stop-Speaking Latency ($\Delta_{\mathrm{int}}\ \downarrow$)**, and **Semantic Coherence (`0–5`)**.
> - **Shared-Clock Stereo Floor**: Full-duplex benchmarks must record the left channel (user) and right channel (assistant) on one shared sample clock; one-way latency or static QA scores cannot stand in for live duplex feel.

### Core Notation Quick Reference

| Symbol | Meaning and Engineering Intuition | First Appears |
|---|---|---|
| $T_{\mathrm{plan}},\ T_{\mathrm{init}},\ \Delta_{\mathrm{TRP}},\ T_{\mathrm{lead}}$ | Language planning time, vocal articulation margin, modal human turn gap, and concurrent pre-planning lead | §18.2.1 |
| $\Delta f_{\mathrm{ppm}},\ N_{\mathrm{drift}}$ | Dual-oscillator relative clock skew (`ppm`) and cumulative drifted sample count | §18.2.1 |
| $B,\ P,\ L,\ \mu,\ \mathbf{W}[p, k]$ | PBFDAF block length, partition count, total filter taps, normalized step size, and frequency-domain adaptive weights | §18.2.2 |
| $x[n],\ d[n],\ e[n],\ \xi_{\mathrm{Geigel}},\ \theta_{\mathrm{dtd}}$ | Far-end speaker reference, microphone capture, residual error, Geigel double-talk ratio, and freeze threshold | §18.2.3 |
| $\mathrm{RTO},\ \mathrm{SRTT},\ D_{\mathrm{jb}}$ | TCP retransmission timeout, smoothed round-trip time, and adaptive jitter-buffer target (`ms`) | §18.3.1 |
| $\Delta_{\mathrm{hang}},\ N_{\mathrm{hang}},\ H_{\mathrm{ms}}$ | Acoustic VAD hangover latency tax, hangover frame count, and frame hop duration (`ms`) | §18.4.1 |
| $p_{\mathrm{shift}},\ p_{\mathrm{hold}},\ S_{\mathrm{shift}},\ S_{\mathrm{hold}}$ | VAP far-window shift and hold probabilities and their corresponding joint binary state sets | §18.4.2 |
| $p_{\mathrm{eot}},\ D_{\mathrm{end}},\ S_{\mathrm{barge}},\ D_{\mathrm{ov}},\ g_{\mathrm{onset}}$ | End-of-turn probability, adaptive silence window, four-feature barge-in score, overlap duration, and onset energy slope | §18.4.3 |

---

<a name="sec-18-1"></a>

## 18.1 30-Second Speakerphone Self-Interruption Triage and the 16-Step Mic-to-Ear Chain

<a name="sec-18-1-1"></a>

### 18.1.1 Speakerphone Self-Interruption on Scene and the 4-Step Zero-Black-Box Triage Flow

Nearly every real-time voice team hits the same maddening failure the week before launch. Engineers spend a week testing over wired or Bluetooth headphones: responses flow cleanly and barge-in feels effortless. Then a product manager unplugs the headset and speaks on a laptop or phone speakerphone. Two syllables into its reply, the assistant abruptly cuts itself off, restarts half a sentence, cuts itself off again, and locks into an endless stuttering loop.

Put on stereo headphones with left and right ears aligned (lower volume first) and listen to one paired stereo contrast from the repo's `rb_t6` bench (left `Ch0` = user mic, right `Ch1` = assistant playback, shared export gain **`0.95242`**):
- **Failure case**: [`rb_t6_07_echo_leak_self_interrupt.ogg`](../assets/audio/real_bench/part2/rb_t6_07_echo_leak_self_interrupt.ogg)—no human speaks into the left microphone, yet the assistant's own speaker output leaks back at **`+48 ms`** delay and only **`-7.5 dB`** attenuation, fooling the right-channel assistant into self-interrupting twice.
- **Healthy control**: [`rb_t6_08_aec_clean_duplex_control.ogg`](../assets/audio/real_bench/part2/rb_t6_08_aec_clean_duplex_control.ogg)—front-end acoustic echo cancellation (AEC) delivers over `20 dB` ERLE, pushing left-channel residual echo below **`-28 dB`** so the assistant delivers the entire turn smoothly with zero false stops.

When speakerphone self-interruption or mysterious deadlocks appear, resist the urge to tweak LLM prompts or crank up VAD thresholds (high thresholds simply make soft-spoken users unheard). Following physical causality, a **4-step field triage flow** pinpoints the fault in five minutes:

1. **Step 1 · Capture and listen to server-side ingress audio**: Immediately record 30 seconds of `16 kHz` mono PCM on the server—*after* client AEC and *before* VAD/ASR—and listen on headphones. Ten seconds of listening cleanly splits three distinct root causes: hearing the assistant's own voice means an **echo-path break**; hearing fan noise surge upward whenever the user stops talking means **AGC pumping**; clean silence clipped mid-thought means **endpointing**.
2. **Step 2 · Audit the acoustic echo reference path and hardware clocks**: If the assistant's voice leaks into the mic recording, check three classic traps in order. First, **Chromium Bug 687574**: routing a WebRTC remote audio track into an `AudioWorklet` or `AudioContext.destination` blinds Chromium's built-in AEC to the far-end reference (you must attach the remote stream to a hidden `<audio>` element so the system pipeline captures the reference; see Figure 18-1). Second, **mobile audio routing**: verify iOS activates `AVAudioSession` mode `.voiceChat` (engaging Apple's hardware VPIO unit) and Android sets `MODE_IN_COMMUNICATION` with `AudioSource.VOICE_COMMUNICATION`. Third, **mixed USB mic + built-in speaker**: check for dual-oscillator clock skew causing echo cancellation to unravel 2–3 minutes into a call.
3. **Step 3 · Inspect OS automatic gain control (AGC) pumping and speaker clipping**: Check silent-gap levels on ingress audio. If black-box OS AGC aggressively boosts background hum above `-30 dBFS` whenever the user pauses, noise pins the VAD open forever. Simultaneously check whether downlink peaks exceed **`-1 dBFS`**: cheap laptop and phone speakers saturate hard near full scale, generating odd-order nonlinear harmonics that destroy linear echo cancellers. On the web, declare browser constraints explicitly and verify live `getSettings()` fields so OS and application AGC never stack:

```javascript
const stream = await navigator.mediaDevices.getUserMedia({
  audio: {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: false,
    sampleRate: 48000,
    channelCount: 1,
  },
});
```

4. **Step 4 · Audit overly aggressive acoustic silence timeouts**: Once ingress audio is echo-free and noise-stable, if users get cut off whenever they pause `350–900 ms` to think mid-sentence, the system relies solely on a short acoustic VAD timer and lacks semantic/prosodic endpointing (sVAD / VAP).

![Figure 18-1: Browser WebRTC echo-reference break traps and mobile hardware audio routing triage map](../figures_en/svg/svg_ch10_browser_aec_pitfalls.svg)

*Figure 18-1 maps the most frequent echo-reference bypasses in web and mobile real-time calls: feeding remote audio directly to `AudioContext` instead of a browser `<audio>` element blinds built-in AEC3 immediately.*

<a name="sec-18-1-2"></a>

### 18.1.2 The 16-Step Millisecond "Mic-to-Ear" Panorama Chain

When developers wire open-source ASR, LLM, and TTS over plain HTTP or WebSocket, they fixate on model inference milliseconds while ignoring **16 sequential stages** spanning edge device, public network, cloud inference, and return playback. Hidden buffer growth, stateless chunk resampling, or bursty packet sends at any single stage turn a `200 ms` lab prototype into a `1,200 ms` walkie-talkie in production.

![Figure 18-2: Complete 16-step millisecond Mic-to-Ear panorama chain arranged as a 4-row by 4-step serpentine flow](../figures_en/svg/svg_v3_v3_03_16step_mic_to_ear.svg)

*Figure 18-2 lays out the full `343 ms` duplex ledger as a 4-row × 4-step serpentine flow—Row 1 Edge Capture and Front-End (`32 ms`), Row 2 Uplink Encode and RTC (`54 ms`), Row 3 Cloud Duplex Core (`195 ms`), and Row 4 Downlink Playback and Loop (`62 ms`)—highlighting the hardware reference tap feeding Step 15 DAC playback back into Step 02 AEC3.*

The table below mirrors all 16 steps and budgets in Figure 18-2 one-to-one, logging buffer bounds, recurring production bugs, and defenses. Normal turn handover runs **`Step 01–15`** in roughly **`338 ms`** (`343 ms` including `Step 16` air coupling); hard barge-in triggers at **`Step 10`** and fires a parallel flush bypass across `Step 11–15`, stopping audible speech at a P50 of `180–200 ms`:

| Step and Domain | Core Processing Stage | Typical Budget | Frame / Buffer Boundary | Common Production Failure | Key Engineering Defense |
|---|---|---:|---|---|---|
| **01 · Row 1 Edge** | Mic ADC capture and OS audio callback | `10 ms` | `48 / 16 kHz` hardware IRQ | Bluetooth HFP forces `8 kHz` CVSD, slicing off fricatives | Prefer wired/UAC wideband capture; monitor rate fallback |
| **02 · Row 1 Edge** | WebRTC AEC3 linear cancel + residual suppression | `10 ms` | `4–10 ms` block + `128 ms` tail | Bug 687574 lost ref, clock skew, speaker clipping | Lock hardware VPIO/reference tap fed from Step 15 |
| **03 · Row 1 Edge** | Causal neural noise suppression (NS) | `10 ms` | Lock-step with Step 02 frames | Aggressive nonlinear NS swallows soft backchannels | Place strictly after AEC; cap spectral attenuation |
| **04 · Row 1 Edge** | Automatic gain control (AGC2) and soft limiter | `2 ms` | Frame envelope tracking | Black-box OS AGC pumps silence hum above VAD floor | Disable stacked AGC; enforce noise floor and soft clip |
| **05 · Row 2 Uplink** | Edge NetEQ polyphase FIR resampling | `4 ms` | Stateful continuous delay line | Stateless per-frame resampling injects `50 Hz` clicks | Keep persistent cross-frame FIR state and skew compensation |
| **06 · Row 2 Uplink** | Low-latency Opus audio encoding | `20 ms` | `20 ms` frame + `2.5 ms` lookahead | Misconfigured `60 ms` frame wastes `40 ms` startup | Lock `20 ms` interactive frames with in-band FEC enabled |
| **07 · Row 2 Uplink** | Strict **`20 ms` RTP Pacing** and SRTP | `5 ms` | Uniform token-bucket pacing | Bursty sends flood links and inflate receiver jitter | Pace packets evenly on `20 ms` ticks with SRTP encryption |
| **08 · Row 2 Uplink** | WebRTC ICE / STUN / TURN / SFU | `25 ms` | UDP traversal and edge relay | Enterprise firewall blocks UDP, forcing `TURN over TCP` | Alert on ICE protocol fallback; route to nearest edge SFU |
| **09 · Row 3 Cloud** | Server unpack, jitter reassembly, clock sync | `15 ms` | Server NetEQ buffer window | Uncompensated reordering or cross-clock drift | Decode Opus, reorder cleanly, align to monotonic clock |
| **10 · Row 3 Cloud** | Schmitt VAD + semantic sVAD + VAP | `20 ms` | `10–32 ms` + 256-state forecast | Mid-sentence pause cut-ins; false stops on `"mm-hmm"` | Three-layer Schmitt + VAP/sVAD arbitration and flush bypass |
| **11 · Row 3 Cloud** | Thinker incremental Prefill and first semantic token | `75 ms` | Chunked Prefill / KV reuse | Prefix cache miss or blocking tool call pushes TTFT >1 s | Pin prefix KV + async filler acknowledgments for tools |
| **12 · Row 3 Cloud** | Talker causal synthesis and first PCM block | `85 ms` | Causal ring buffer (Vol.3 Chapter 17) | Non-causal hard cuts click; missing backpressure wastes GPU | Strict causal ring buffer + `1.5 s` watermark backpressure |
| **13 · Row 4 Downlink** | Downlink paced RTP relay (SFU push) | `25 ms` | `20 ms` uniform downlink pacing | Pushing `500 ms` burst permanently inflates client jitter | Enforce `20 ms` token-bucket egress pacing at server |
| **14 · Row 4 Downlink** | Edge NetEQ PLC and adaptive time-scaling | `20 ms` | `20–40 ms` playback target | Zero-fill pops on loss; stale pre-barge-in packets leak | Opus FEC/PLC concealment + monotonic `epoch` check |
| **15 · Row 4 Downlink** | DAC playback, Hann OLA, and reference tap | `12 ms` | Hardware ring + `played_ms` | Hard stop pops; counting sent words as heard words | `5–10 ms` cosine fade-out, report `played_ms`, tap to Step 02 |
| **16 · Row 4 Loop** | Acoustic air path (speaker back to mic) | `5 ms` | Direct path + room reverb tail | Reverb tail exceeds AEC window or playback clips `-1 dBFS` | Apply `-1 dBFS` downlink limiter to close linear AEC loop |

<a name="sec-18-1-3"></a>

### 18.1.3 Three P0 Production Black Boxes Teams Consistently Miss

ML engineers generally know Steps 10–12 well, yet repeatedly stumble over three invisible plumbing traps at **Steps 05/09, Steps 07/13, and the cross-stage atomic barge-in control plane**:

- **Black Box 1 (Step 05 / 09) · Stateless chunk resampling injects `50 Hz` clicking buzz**: Hardware capture and Opus run at `48 kHz`, while cloud VAD and acoustic front-ends expect `16 kHz`. Calling a stateless `scipy.signal.resample` independently on every `20 ms` (`960`-sample) frame zero-pads the anti-aliasing FIR filter at every chunk edge, creating amplitude steps every `20 ms`—an audible **`50 Hz` periodic buzz and crackle** that wrecks VAD and speaker encoders. Always persist a **stateful streaming polyphase FIR resampler** per session (such as streaming `soxr` or WebRTC's built-in resampler) carrying filter delay lines cleanly across frames.
- **Black Box 2 (Step 07 / 13) · Burst sending permanently inflates client jitter buffers**: A streaming Talker running at `4×–6×` real time often emits `500 ms` (`25` frames of `20 ms`) at once. Flushing all 25 packets into UDP/RTP within `1 ms` tricks the client's adaptive jitter buffer (Step 14 NetEQ) into diagnosing a `500 ms` network jitter spike, permanently raising its playback target by `+150–300 ms`. Normal turns slow down and barge-in leaves half a second of stale audio playing. The only fix is a strict **`20 ms` token-bucket RTP pacer** on server egress (allowing at most 1–2 pre-buffered frames on initial launch).
- **Black Box 3 (Cross-Stage Step 10–15 Control Plane) · Six-queue atomic flush, monotonic `epoch`, and `played_ms` write-back**: When barge-in triggers, stale reply artifacts sit simultaneously across **six queues**: (1) Thinker text stream, (2) text hygiene buffer, (3) Talker acoustic token queue, (4) vocoder PCM queue, (5) server `20 ms` downlink pacing queue, and (6) client Step 14/15 NetEQ and soundcard hardware ring. Stopping cloud inference without flushing edge playback lets `400 ms` of stale speech finish; worse, 2–3 in-flight RTP packets arriving `30 ms` after flush pop out as eerie "ghost syllables." Bind every assistant turn to a strictly increasing integer **`epoch`**: on barge-in, increment `epoch`, broadcast `Flush(epoch)`, drop every packet bearing an older `epoch`, apply a **`5–10 ms` cosine fade-out** on the active DAC buffer, and report hardware-consumed **`played_ms`** (e.g., server sent `18` words spanning `3.2 s`, while client actually played `played_ms = 1,420 ms`, reaching word `8`) so cloud context truncates accurately.

With the 16-step panorama mapped, we now follow the acoustic wave through its three toughest engineering gates: edge echo cancellation and double-talk protection (`§18.2`), loss-resilient real-time transport and telephony (`§18.3`), and cloud turn projection with semantic interruption arbitration (`§18.4`).

---

<a name="sec-18-2"></a>

## 18.2 Acoustic Echo Cancellation and Double-Talk Protection: PBFDAF AEC3 and Geigel Freezing (`G26`)

<a name="sec-18-2-1"></a>

### 18.2.1 Human `200 ms` Dialogue Physics and the `62.5 ppm` Dual-Oscillator Drift Check

Pushing full-duplex latency toward `200–300 ms` is not an arbitrary benchmark obsession; it tracks human conversational biology. Stivers et al. (2009, *PNAS*) analyzed natural conversation across ten languages and found modal inter-turn gaps clustered tightly near **`200 ms`** (with `10%–15%` slight negative-gap overlap). Yet Levinson (2016) showed that formulating a reply—comprehending intent, selecting words, and planning phonology—takes the human brain **`~600 ms`** (`~650 ms` including vocal initiation margin $T_{\mathrm{init}}$). Together they form the classic **`200 ms` cognitive paradox**:

$$
\Delta_{\mathrm{reactive}} \ge T_{\mathrm{plan}} + T_{\mathrm{init}} \approx 600\ \mathrm{ms} \gg \Delta_{\mathrm{TRP}} \approx 200\ \mathrm{ms}, \qquad
T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{18-1}
$$

Here, $\Delta_{\mathrm{reactive}}$ denotes the lower bound of strictly reactive "wait until silence, then think" behavior, $T_{\mathrm{plan}}$ is language planning latency, $T_{\mathrm{init}}$ is articulation startup margin, $\Delta_{\mathrm{TRP}}$ is the natural turn-relevance gap, and $T_{\mathrm{lead}}$ is the required concurrent pre-planning lead. Even ignoring $T_{\mathrm{init}}$, the brain must start drafting `600 - 200 = 400 ms` *before* the partner finishes speaking. Voice systems face the exact same physics: microphones must stay live and online tracking must run continuously while the speaker or user is still active (Figure 18-3).

![Figure 18-3: Cross-linguistic human turn-transition gap (TRP) distribution and the 600 ms pre-planning cognitive paradox](../figures_en/fig45_ch09_trp_human_gap_hist.png)

*Figure 18-3 (left) overlays four voice system families onto the human turn-gap histogram (delays past `1,000 ms` trigger "Hello? Are you still there?" collisions); the right panel illustrates how full-duplex systems hide planning inside the speaker's closing segment $t < 0$.*

Keeping the mic open hits a hard physical obstacle immediately: acoustic echo paths span tens to hundreds of milliseconds of room reflections, and separate capture/playback devices suffer **dual-oscillator clock drift**. As introduced in Vol.1 Chapter 2, if a laptop's internal speaker runs at exactly `48,000 Hz` while an external USB mic's quartz crystal (`±100 ppm` typical tolerance) runs at `48,003 Hz`, their relative skew is $\Delta f_{\mathrm{ppm}} = 3 / 48{,}000 = \mathbf{62.5\ \mathrm{ppm}}$. Over $T_{\mathrm{sec}}$ seconds of continuous calling, cumulative sample drift and time offset grow linearly:

$$
N_{\mathrm{drift}}(T_{\mathrm{sec}}) = f_s \cdot \Delta f_{\mathrm{ppm}} \times 10^{-6} \cdot T_{\mathrm{sec}}, \qquad
\Delta t_{\mathrm{drift}}(T_{\mathrm{sec}}) = \Delta f_{\mathrm{ppm}} \times 10^{-3} \cdot T_{\mathrm{sec}}\ (\mathrm{ms}) \tag{18-2}
$$

Here, $f_s$ denotes the hardware sampling rate, $\Delta f_{\mathrm{ppm}}$ is relative clock skew in parts per million, and $T_{\mathrm{sec}}$ is elapsed call duration in seconds. Run a 15-second mental check: `3` samples per second becomes `180` samples (`3.75 ms`) in `1 min`, and **`540` samples (`11.25 ms`) in `3 min (180 s)`**. Mapped into a `16 kHz` AEC processing domain, that equals **`180` filter taps**—sliding completely out of a `128`-tap (`8 ms`) short tail window or crashing backward across the causal zero-delay wall, collapsing ERLE to `0 dB` within three minutes. Production hardware either locks mic and speaker to one shared master clock (integrated conference speakerphones) or runs a continuous **Asynchronous Sample Rate Converter (ASRC)** driven by a skew estimator like WebRTC AEC3's clock-drift module.

<a name="sec-18-2-2"></a>

### 18.2.2 Why Partitioned Block Frequency-Domain Adaptive Filtering (PBFDAF AEC3) Slashes Compute by 20×

With clocks locked, echo cancellation has a clean objective. The microphone captures room-convolved far-end playback plus near-end speech and noise: $d[n] = (h * x)[n] + s[n] + v[n]$. Armed with the exact far-end playback reference $x[n]$, an adaptive filter learns an estimate $\hat{h}[n]$ of the room impulse response, synthesizes estimated echo $\hat{y}[n] = (\hat{h} * x)[n]$, and subtracts it to yield clean residual $e[n] = d[n] - \hat{y}[n]$.

Naive time-domain NLMS performs an $L$-tap inner product and weight update on every incoming sample. Covering a `128 ms` room reflection tail at `16 kHz` requires $L = 2{,}048$ taps—roughly `65.5 MFLOP/s` on CPU alone. Stuffing all $L = 2{,}048$ taps into one giant FFT slashes arithmetic, yet forces the pipeline to wait for `2,048` samples (**`128 ms` algorithmic block delay**), blowing the duplex budget on arrival.

**WebRTC AEC3** breaks the impasse with **Partitioned Block Frequency-Domain Adaptive Filtering (PBFDAF)**: it slices the long $L$-tap impulse response into $P$ short partitions of length $B$ samples ($L = P \cdot B$; at `16 kHz`, $B = 64$ samples = **`4 ms`** block delay paired with $P = 32$ partitions covers the full `128 ms` tail). Each partition executes **50% Overlap-Save** via **`2B`-point FFTs**, turning linear convolution into pointwise complex multiply-accumulate in frequency:

$$
\mathbf{Y}[m, k] = \sum_{p=0}^{P-1} \mathbf{W}_p[m, k]\,\mathbf{X}[m - p, k], \qquad
\mathbf{y}_{\mathrm{blk}}[m] = \operatorname{iFFT}_{2B}\!\left(\mathbf{Y}[m]\right)_{B:\,2B-1} \tag{18-3}
$$

Here, $m$ indexes blocks, $k \in \{0, \dots, B\}$ indexes non-negative frequency bins of a `2B`-point real FFT, $\mathbf{X}[m - p, k] = \operatorname{FFT}_{2B}\!\big([\mathbf{x}_{\mathrm{blk}}[m-p-1],\, \mathbf{x}_{\mathrm{blk}}[m-p]]\big)$ forms the frequency delay line concatenating the previous and current blocks, and $\mathbf{W}_p[m, k]$ holds partition-$p$ adaptive weights. After the inverse FFT, **the first $B$ samples corrupted by circular wrap-around are discarded, keeping only the trailing $B$ samples** as exact linear convolution output.

Why does this cut compute by more than an order of magnitude? Per block of $B$ samples, time-domain NLMS needs $O(B \cdot L) = O(P B^2)$ multiply-adds, whereas PBFDAF runs a small fixed number of `2B`-point FFTs ($O(B\log_2 B)$) plus $P$ pointwise complex multiplies of length $B+1$ ($O(PB)$). The per-block compute savings ratio approximates:

$$
\rho_{\mathrm{PBFDAF}} \approx \frac{2 P B^2}{c_{\mathrm{fft}}\, B\log_2(2B) + 4 P B} \tag{18-4}
$$

Here, the numerator reflects time-domain forward and update multiply-adds per block, $c_{\mathrm{fft}}$ is the FFT/iFFT constant factor, and $4PB$ accounts for $P$-partition complex multiply-accumulates. Plugging in $B = 64,\ P = 32$ ($L = 2{,}048$) puts the numerator near `262k` operations and the denominator near `10k–14k` real operations—an approximate **`20×` speedup** at a rock-bottom **`4 ms`** block latency, lightweight enough to run constantly on laptop and mobile CPUs.

Running `overlap_save_linear_conv` inside pure-NumPy kernel [`codes/kernels/g26_pbfdaf_aec_dtd.py`](../codes/kernels/g26_pbfdaf_aec_dtd.py) verifies that `2B`-point partitioned Overlap-Save matches exact time-domain `np.convolve` with maximum absolute error $< 10^{-12}$ (float64 machine precision, ~3 `ulp` for `overlap_save_max_err`).

<details><summary>[Math Deep Dive] Why Overlap-Save Requires 2B-Point FFTs and Discards the First Half: A 2-Sample Check</summary>

Multiplying two $N$-point DFTs computes **circular convolution**, where tail energy past index $N-1$ wraps around to index `0` and corrupts the start of the block. Take $B = 2$, input block $\mathbf{x} = [1, 2]$ (previous block all zeros), and filter $\mathbf{h} = [1, 1]$:
- Direct $B = 2$ circular convolution yields $y_{\mathrm{circ}}[0] = h[0]x[0] + h[1]x[1] = 1 + 2 = \mathbf{3}$, corrupting the true linear convolution's leading `1` (`[1, 3, 2]`) with the wrapped-around `2`.
- Expanding to $2B = 4$ points with padded input `[0, 0, 1, 2]` and padded filter `[1, 1, 0, 0]` gives 4-point circular output `[0, 0, 1, 3]`. Discarding the wrap-contaminated first $B = 2$ entries leaves **`[1, 3]`**, matching the first two samples of exact linear convolution identically. During PBFDAF weight updates, the frequency gradient must likewise be inverse-transformed, zeroed on its trailing $B$ samples, and re-transformed (**constrained gradient projection**) to block inter-block weight aliasing.

</details>

<a name="sec-18-2-3"></a>

### 18.2.3 Double-Talk Divergence and Geigel Double-Talk Detection (DTD) Freezing (`G26` Bench)

PBFDAF converges rapidly during far-end single-talk (assistant speaking, user silent), yet hits an immediate disaster during the signature full-duplex event: **double-talk** (user barges in while the assistant is still speaking). Decomposing the residual error inside the PBFDAF update equation reveals why:

$$
e[n] = \underbrace{(h - w_n) * x[n]}_{e_{\mathrm{echo}}[n]} + \underbrace{s[n] + v[n]}_{s_{\mathrm{near}}[n]}, \qquad
\mathbf{W}_p[m+1, k] = \mathbf{W}_p[m, k] + \mathcal{P}_{\mathrm{causal}}\!\left(\frac{\mu\,\mathbf{E}[m, k]\,\mathbf{X}^*[m-p, k]}{\hat{P}_X[m, k] + \delta}\right) \tag{18-5}
$$

Here, $e_{\mathrm{echo}}[n]$ denotes the true echo residual, $s_{\mathrm{near}}[n] = s[n] + v[n]$ is near-end human speech plus ambient noise, $\mu \in (0, 1]$ is the normalized step size, and $\mathbf{E}[m, k]$ is the spectrum of the zero-padded error block `[0_B, e_blk]`. In the denominator, $\hat{P}_X[m, k]$ tracks smoothed far-end power across partitions, $\delta$ prevents divide-by-zero in silence, and $\mathcal{P}_{\mathrm{causal}}(\cdot)$ enforces the causal time-domain gradient constraint.

The instant the user speaks over the assistant, loud near-end speech $s[n]$ floods $e[n]$. Left unchecked, the adaptive filter mistakes that massive signal for echo-model error and blasts it straight into the room weights $\mathbf{W}_p$, blowing up a cleanly converged model within tens of milliseconds.

**Worked hand check of double-talk divergence:** Consider a 1-tap scalar filter with true echo path $h = 0.5$, constant reference $x = 1.0$, step size $\mu = 0.5$, and initial weight $w_0 = 0$.
- **Steps 1–2 (far-end single-talk, $s = 0$, mic $d = 0.5$)**: Step 1 sees error `0.5` and updates $w_1 = 0 + 0.5 \times 0.5 = \mathbf{0.25}$; step 2 sees error `0.25` and updates $w_2 = 0.25 + 0.5 \times 0.25 = \mathbf{0.375}$, converging swiftly toward `0.5`.
- **Step 3 (user barges in loudly at $s_3 = 2.0$, mic jumps to $d_3 = 2.5$)**: Without freezing, the filter treats `2.5 - 0.375 = 2.125` as pure echo error and leaps to $w_3 = 0.375 + 0.5 \times 2.125 = \mathbf{1.4375}$—nearly **`3×`** the true echo gain `0.5`! Once the user stops, the blown weights inject huge synthetic echo back into the uplink.

The cure is a **Double-Talk Detector (DTD)**: whenever near-end speech is detected, clamp step size $\mu$ to zero (freezing healthy weights in place while continuing to subtract echo) and unfreeze once the user pauses. The classic lightweight criterion is the **Geigel DTD** (augmented in production AEC3 by subband echo coherence and normalized cross-correlation):

$$
\xi_{\mathrm{Geigel}}[m] = \frac{\max_{n \in \text{blk } m} |d[n]|}{\max_{0 \le i < L} |x[mB - i]| + \varepsilon} > \theta_{\mathrm{dtd}} \implies \mu[m] = 0 \tag{18-6}
$$

Here, the numerator takes the peak microphone amplitude in block $m$, the denominator takes the peak far-end reference across the filter's full $L = P B$ span plus $\varepsilon$, and $\theta_{\mathrm{dtd}}$ is the freeze threshold (typical acoustic coupling is below `0.5`, so production settings use `0.50–0.65` with a `2`-block hangover). Re-checking our 30-second example at $\theta_{\mathrm{dtd}} = 0.65$: steps 1–2 yield $0.5 / 1.0 = 0.50 \le 0.65$ (normal adaptation); at step 3, the ratio spikes to $2.5 / 1.0 = \mathbf{2.50} > 0.65$, clamping $\mu = 0$ and keeping $w_3 = 0.375$ unharmed.

Running the full three-phase simulation in [`codes/kernels/g26_pbfdaf_aec_dtd.py`](../codes/kernels/g26_pbfdaf_aec_dtd.py) (`B = 32, P = 2, L = 64`: Phase 1 single-talk convergence, Phase 2 loud near-end barge-in, Phase 3 return to single-talk) reveals a stark **`+62.54 dB`** gap:

| Evaluation Phase (`G26` Deterministic Seed `7`) | Geigel DTD Enabled (`tau = 0.5`) | DTD Disabled (Unfrozen Counterexample) | Engineering Interpretation |
|---|---:|---:|---|
| **Phase 1 · End of Single-Talk ERLE** | **`+32.19 dB`** | `+32.19 dB` | Before double-talk, both filters converge cleanly to strong suppression |
| **Phase 2 · Loud Double-Talk True-Echo ERLE** | **`+36.55 dB`** (`14` blocks frozen) | **`-25.99 dB`** | Unfrozen weights explode, dropping **`62.54 dB`** below the DTD-protected filter |
| **Phase 3 · Post-Barge-In Residual ERLE** | **`+36.31 dB`** | **`-23.55 dB`** | DTD recovers instantly with zero damage; unfrozen weights suffer prolonged self-interruption |

![Figure 18-4: Full-duplex physical defenses—AEC echo cancellation loop with DTD freeze (left) and VAP 2.0 s future activity heatmap (right)](../figures_en/fig150_concept_aec_loop_vap_heatmap.png)

*Figure 18-4 summarizes the closed linear AEC, DTD freeze, and residual-suppression loop on the left, previewing the 2.0-second VAP joint turn-forecast heatmap developed in §18.4 on the right.*

> **Failure Boundary**: Linear PBFDAF cancels only linear acoustic reflections and cannot remove nonlinear speaker clipping or chassis buzz. Production edge stacks therefore run a three-piece chain: a `-1 dBFS` downlink soft limiter, linear AEC3 removing `20–35 dB` of primary echo, and a lightweight nonlinear **Residual Echo Suppressor (RES)** such as `DTLN-aec` (`arXiv:2010.14337`; see ICASSP AEC Challenge `arXiv:2009.04972`).

Once edge AEC3 strips echo and Opus compresses clean audio into `20 ms` frames, those packets must cross jittery, lossy wireless networks to cloud GPUs. Pick a file-oriented ordered transport protocol here, and one subway handoff wipes out every millisecond saved upstream.

---

<a name="sec-18-3"></a>

## 18.3 Real-Time Transport Laws: Accurate TCP Blackout Mechanics vs. the Four-Role WebRTC Map and SIP/PSTN

<a name="sec-18-3-1"></a>

### 18.3.1 Why Wireless Loss Freezes WebSocket (TCP) for `600 ms`: Three Distinct Stack Scenarios

Backend engineers prototyping their first voice agent naturally reach for browser `WebSocket` streams: it is full-duplex and skips STUN/TURN setup. On wired office Ethernet, it works fine. Take that same app onto 4G/5G or cafe Wi-Fi, however, and calls suffer eerie half-second dead air followed by a sped-up burst of garbled audio.

The culprit is **TCP's strict in-order delivery (Head-of-Line Blocking) and retransmission timeout**. Many informal blog posts claim loosely that "losing any single TCP packet triggers a `200 + 400 = 600 ms` freeze," which is inaccurate on modern OS network stacks. To build intuition that matches real packet captures, distinguish three concrete loss regimes (assuming `20 ms` audio packets, `40 ms` one-way delay, `RTT = 80 ms`):

1. **Regime 1 · Isolated single-packet loss during continuous streaming (Fast Retransmit rescue, `~140 ms`)**: Packet `#3` drops in transit, while `#4`, `#5`, and `#6` arrive cleanly. The receiver sends a duplicate ACK for `#3` on each out-of-order arrival; after three DupACKs at roughly **`t = 140 ms`**, the sender fires **Fast Retransmit** without waiting for RTO. Even so, the receiver kernel holds packets `#4..#9` locked in its socket buffer for that entire `140 ms` before releasing them to the app.
2. **Regime 2 · Isolated tail-packet loss (modern Linux RACK-TLP rescue, `~160 ms`)**: If the final packet of an utterance drops—leaving no trailing packets to generate three DupACKs—modern Linux (`>= 4.15` running **RFC 8985 RACK-TLP** by default) avoids a full RTO by firing a Tail Loss Probe at **`PTO = max(2 · SRTT, 10 ms) = 160 ms`**.
3. **Regime 3 · What actually triggers the `600 ms` voice blackout (wireless `200–300 ms` transient fade or burst loss)**: During elevator Wi-Fi roams, cellular handoffs, or signal fades, wireless links experience **`200–300 ms` transient blackouts** or burst losses that break subsequent ACKs *and* swallow the first probe or retransmission. The sender falls back to **Linux's minimum retransmission timeout `TCP_RTO_MIN = 200 ms`** (note that standard **RFC 6298** specifies an even harsher conservative `1.0 s` floor). Retransmission #1 fires at `t = 200 ms` inside the blackout and is lost; exponential backoff doubles the timer to **`400 ms`**; retransmission #2 finally clears the blackout at **`t = 200 + 400 = 600 ms`**, arriving at **`t = 640 ms`**, when the kernel dumps `#3` plus all buffered `#15..#32` packets at once—creating `0.6 s` of dead silence followed by a fast-forward avalanche.

For file downloads, strict ordered completeness is sacred. For live full-duplex speech, **half a syllable lost `300 ms` ago is already expired—drop it and conceal the gap smoothly rather than holding fresh audio hostage**.

![Figure 18-5: TCP head-of-line blocking voice blackout versus WebRTC UDP/NetEQ/FEC non-blocking low-latency delivery](../figures_en/fig149_concept_webrtc_udp_vs_tcp_hol.png)

*Figure 18-5 contrasts TCP's in-order hold-and-burst blackout under wireless loss against WebRTC's smooth non-blocking delivery over UDP, NetEQ, and Opus FEC/PLC.*

<a name="sec-18-3-2"></a>

### 18.3.2 The Four-Role WebRTC Map: Learn the Roles Before the Acronyms

To dismantle the wall of telecom acronyms that intimidates newcomers, organize the entire **WebRTC real-time media stack** into **four everyday roles**, then map each standard protocol onto its job:

| Role Group | Core Responsibility (Role First) | Protocols / Components | Key Engineering Mechanism and Common Traps |
|---|---|---|---|
| **Role 1 · Courier and Timekeeper** | Send timed packets without waiting on losses, and report live loss/jitter | **`UDP` + `RTP` + `RTCP`** | Packs each `20 ms` frame into RTP (sequence number + sample timestamp); RTCP periodically reports RTT, jitter, and loss for adaptive bitrate |
| **Role 2 · End-to-End Lock** | Negotiate keys and encrypt every audio packet over UDP | **`DTLS` + `SRTP`** | DTLS handles handshake authentication; SRTP applies lightweight symmetric encryption to every RTP payload per browser security rules |
| **Role 3 · Firewall Traversal and Relay** | Connect clients behind NAT routers and corporate firewalls to cloud nodes | **`ICE` / `STUN` / `TURN` + `SFU`** | STUN discovers public NAT bindings; TURN relays across symmetric NATs; **high-risk trap: corporate firewalls blocking UDP silently force `TURN over TCP`, resurrecting head-of-line blocking!** SFUs route media into cloud agents |
| **Role 4 · De-Jitter and Concealment** | Smooth erratic arrivals and mask isolated packet losses imperceptibly | **`NetEQ` + `Opus FEC / NACK / PLC`** | NetEQ dynamically resizes playout delay via pitch-synchronous time scaling; Opus layers **in-band LBRR (FEC)**, targeted **NACK**, and edge **PLC** |

Inside Role 4, NetEQ's adaptive jitter-buffer target follows a clean latency-vs-smoothness tradeoff:

$$
D_{\mathrm{jb}} = \operatorname{clip}\!\left(\bar{J} + k_J \cdot \sigma_J,\; D_{\min},\; D_{\max}\right) \tag{18-7}
$$

Here, $D_{\mathrm{jb}}$ denotes the target jitter-buffer depth (`ms`), $\bar{J}$ and $\sigma_J$ are the measured inter-arrival jitter mean and standard deviation, $k_J$ is a safety multiplier (`2–3`), and $D_{\min}, D_{\max}$ bound interactive delay (typically `20–120 ms`). Mentally check: steady `5 ms` jitter holds playout near `20–30 ms`, whereas server burst sends pushing $\sigma_J$ to `50 ms` slam the buffer past `120 ms`—the exact mathematical reason `§18.1.3` mandates strict `20 ms` egress RTP pacing.

For capacity planning, verify the **Opus `20 ms` + header overhead ledger**: a `24 kbps` stream puts `60` bytes of payload in each `20 ms` packet; adding `IP (20 B) + UDP (8 B) + RTP (12 B) = 40 B` of headers at `50` packets/s yields $(60 + 40) \times 8 \times 50 = \mathbf{40\ \mathrm{kbps}}$ total wire rate. Halving frame length to `10 ms` (`100` packets/s) doubles header overhead to `56 kbps` for only `10 ms` gain, keeping `20 ms` the universal interactive sweet spot.

During production debugging, inspect three live metrics in `chrome://webrtc-internals`: confirm the active `candidate-pair` `protocol` stays `udp` (falling to `tcp` or `tls` reveals silent `TURN over TCP` firewall downgrade); divide `jitterBufferDelay / jitterBufferEmittedCount` to read real edge buffering in milliseconds; and track `concealedSamples / totalSamplesReceived` to measure PLC ratio, alerting for regional SFU failover whenever concealment stays above `5%`.

![Figure 18-6: Packet-loss zero-fill versus linear PLC waveforms and Bluetooth HFP / G.711 narrowband high-frequency cutoff](../figures_en/fig51_ch10_plc_hfp_spectrum_loss.png)

*Figure 18-6 (top) shows how concealment choices preserve waveform continuity—audition [`ch12_loss5_zerofill.wav`](../codes/chapters/ch12/audio/ch12_loss5_zerofill.wav) vs. [`ch12_loss5_linear_plc.wav`](../codes/chapters/ch12/audio/ch12_loss5_linear_plc.wav)—while the bottom panel exposes narrowband high-frequency erasure under Bluetooth HFP CVSD and PSTN G.711.*

<a name="sec-18-3-3"></a>

### 18.3.3 `[Engineering Elective · Carrier Hotlines Only]` Four Telecom Pitfalls of `8 kHz` SIP / PSTN

If your product serves web and mobile apps exclusively, skip straight to `§18.4`. Any deployment connecting to legacy carrier phone lines (PSTN) must clear four telecom pitfalls upfront:

1. **Signaling vs. Media Split (SIP vs. RTP)**: SIP (`INVITE / SDP / 200 OK / ACK / BYE`, plus `REFER` for warm transfers to human agents) governs call setup and teardown only; live speech rides separate UDP/RTP streams. Always capture both planes separately when diagnosing one-way audio behind NAT.
2. **`8 kHz` G.711 ($\mu$-law / A-law) Narrowband Black Hole and Transcoding Tax**: Legacy PSTN defaults to `8 kHz`, 8-bit logarithmic G.711 (`300–3,400 Hz` passband). Upsampling `8 kHz` audio naively into standard `16 kHz` `80-Mel` models leaves `3.4–8.0 kHz` completely empty—blacking out **`32.5%` (Slaney 26/80) to `43.8%` (HTK 35/80)** of Mel bins and confusing voiceless fricatives `/s, sh, f/` (hear [`ch12_pstn_g711_mulaw_3k4.wav`](../codes/chapters/ch12/audio/ch12_pstn_g711_mulaw_3k4.wav)). Whenever SIP trunks support wideband, prioritize **`G.722` (`16 kHz`)** or **`Opus`** ahead of `PCMU/PCMA` in SDP offers, and include G.711 channel augmentation during fine-tuning.
3. **Out-of-Band RFC 4733 DTMF Keypad Events**: Never ask a speech LLM to guess dial-tone audio when callers "press 1 for an agent" or enter an ID number; parse out-of-band RTP **`RFC 4733 telephone-event`** packets directly. Its classic dual-tone grid (`697 / 770 / 852 / 941 Hz` paired with `1209 / 1336 / 1477 / 1633 Hz`) intentionally avoids integer harmonic multiples to resist false triggers from human voices.
4. **2-Wire/4-Wire Hybrid Line Echo and Non-Blocking Streaming AMD**: Analog-to-digital telephone hybrids reflect variable-delay line echo requiring gateway-grade telecom AEC. Outbound callers also need lightweight streaming Answering Machine Detection (AMD) that distinguishes a human `"Hello?"` from voicemail greetings inside `1.5 s` without stalling live human pickups.

Clean, continuous, low-jitter audio has now reached the cloud gate (Steps 09–10). Next comes the subtlest, most "socially intelligent" hurdle in full-duplex interaction: when a user pauses for `0.6 s`, are they searching for the next word or finished speaking? When they vocalize over the assistant, is it polite `"mm-hmm"` encouragement or an urgent cut-in?

---

<a name="sec-18-4"></a>

## 18.4 Turn Projection and Semantic Barge-In: Acoustic VAD, 256-State VAP (`G27`), and Multimodal sVAD

<a name="sec-18-4-1"></a>

### 18.4.1 Acoustic VAD Schmitt Hysteresis, Hangover Tax, and the Empty Feasible Region Paradox

The lowest-level gatekeeper is **acoustic VAD**, deciding whether each `10–32 ms` frame contains human voice. A single probability threshold shatters utterances across the `50–100 ms` stop-consonant closures of `/p, t, k/`. Production systems therefore use a **Schmitt dual-threshold hysteresis trigger with hangover countdown**: speech activates only after consecutive frames exceed a high onset threshold $\theta_{\mathrm{hi}}$ (e.g., `0.65`), and stays active while probability remains above a lower hold threshold $\theta_{\mathrm{lo}}$ (e.g., `0.35`), resetting a hangover counter $N_{\mathrm{hang}}$ until $N_{\mathrm{hang}}$ consecutive silent frames elapse.

That protection imposes a fixed end-of-utterance wait—the **hangover latency tax**:

$$
\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}} \tag{18-8}
$$

Here, $\Delta_{\mathrm{hang}}$ denotes the mandatory hangover wait (`ms`), $N_{\mathrm{hang}}$ is the hangover hold frame count, and $H_{\mathrm{ms}}$ is the acoustic VAD frame hop (`ms`). Watch the off-by-one boundary: at `20 ms` hop, bridging a `240 ms` (`12`-frame) pause safely requires **`N_hang = 13`** (`260 ms`); setting exactly `12` hits zero and clips the utterance right at frame 12.

This reveals the unsolvable **empty feasible region paradox** of pure acoustic endpointing. Suppose downstream transport, inference, and synthesis already consume `350 ms` out of a `500 ms` response budget, leaving at most `150 ms` for VAD hangover. Yet protecting a `400 ms` mid-sentence thinking pause demands hangover above `400 ms`. The feasible interval $(400,\ 150] = \varnothing$ is empty (Figure 18-7)!

![Figure 18-7: Single-threshold VAD shattering versus Schmitt hysteresis and the empty feasible region between 400 ms pause safety and a 500 ms latency budget](../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png)

*Figure 18-7 contrasts single-threshold chatter against smooth Schmitt hysteresis on the left, while the right panel maps the `250 ms` empty feasible gap proving that tuning acoustic silence thresholds alone can never reconcile patience with speed.*

Even though acoustic VAD cannot solve semantic turn-taking alone, selecting a low-jitter, music-resistant, cleanly licensed detector remains a vital first line of defense:

| Open-Source Acoustic VAD | Hop / Footprint | Key Engineering Traits | Licensing and Selection Guidance |
|---|---|---|---|
| **`Silero-VAD`** | `32 ms` / `~1.9 MiB` ONNX | Mature ecosystem, multilingual robustness, sub-millisecond CPU inference | **`[Commercial Green]` MIT**, default baseline for general deployments |
| **`FireRedVAD`** (`arXiv:2603.10420`) | `10 ms` / `0.6M` DFSMN | High streaming F1 plus 3-class `Speech/Singing/Music` mVAD blocking music hallucinations | **`[Commercial Green]` Apache-2.0**, top choice for Mandarin and music-heavy audio |
| **`FSMN-VAD`** (FunASR) | `10 ms` / lightweight FSMN | Well adapted to Mandarin speech and telephony channels, easy integration | **`[Commercial Green]` Apache-2.0**, proven Mandarin stack component |
| **`TEN-VAD`** | `10 / 16 ms` micro-hop | Ultra-short hop minimizes hangover tail for snappy edge response | **`[Conditional Yellow]` Apache-2.0 + Non-OSI non-compete clause**, legal review required |

<a name="sec-18-4-2"></a>

### 18.4.2 256-State Voice Activity Projection (VAP) and `G27` Verification

Breaking out of the acoustic empty feasible region requires answering one forward-looking question the instant a pause begins: **"Over the next `2.0 s`, should I take the floor, or is the speaker just catching a breath before continuing?"** Ekstedt and Skantze's **Voice Activity Projection (VAP, `arXiv:2205.09812`)** answers this cleanly through self-supervision.

VAP ingests raw stereo conversation directly—requiring zero hand-labeled turn boundaries—by predicting objective future voice activity from recorded human dialogues. It partitions the upcoming **`2.0 s`** into **four non-uniform bins expanding from fine to coarse**: **`[0.2 s, 0.4 s, 0.6 s, 0.8 s]`** (summing to `2.0 s`). Near bins track immediate 200-millisecond starts and stops; far bins capture who holds the macro floor. Each bin assigns `1` bit (`1` active / `0` silent) to Speaker A (current holder) and `1` bit to Speaker B (listener), producing $2 \times 4 = \mathbf{8}$ bits—exactly **$2^8 = 256$ mutually exclusive joint future states** emitted by one `256`-way Softmax distribution $\mathbf{p} \in \Delta^{255}$.

How does this `256`-way distribution cleanly separate a brief listener backchannel (`"mm-hmm"`—keep speaking) from a genuine takeover (yield immediately)? Through **far-window marginalization (`p_future` semantics)**: evaluate only the macro floor-owning rear bins (bins 2 and 3, spanning **`0.6–2.0 s`**) and partition all 256 states into four disjoint sets:
- **$S_{\mathrm{shift}}$ (Shift set)**: current speaker silent, listener active in the far window;
- **$S_{\mathrm{hold}}$ (Hold set)**: current speaker active, listener silent in the far window. Crucially, states where the listener briefly chimes `"mm-hmm"` in the near `0.0–0.6 s` window and falls quiet afterward land naturally inside $S_{\mathrm{hold}}$.
- Mutual silence ($S_{\mathrm{sil}}$) and sustained far-window overlap ($S_{\mathrm{ov}}$) are omitted from the conditional denominator, yielding normalized shift probability:

$$
p_{\mathrm{shift}} = \frac{\sum_{s \in S_{\mathrm{shift}}} p(s)}{\sum_{s \in S_{\mathrm{shift}}} p(s) + \sum_{s \in S_{\mathrm{hold}}} p(s)}, \qquad
p_{\mathrm{hold}} = 1 - p_{\mathrm{shift}} \tag{18-9}
$$

Here, $p(s)$ denotes the predicted probability of joint state $s \in \{0, \dots, 255\}$, $S_{\mathrm{shift}}$ and $S_{\mathrm{hold}}$ are the far-window shift and hold state sets, and $p_{\mathrm{shift}} \in [0, 1]$ governs floor handover.

![Figure 18-8: Four-state continuous-time Markov hazard ring and VAP 256-state non-uniform future window encoding](../figures_en/svg/svg_ch09_ctmc_vap_windows.svg)

*Figure 18-8 maps the four-state silence/overlap stochastic race on the left and VAP's expanding `0.2 / 0.4 / 0.6 / 0.8 s` window encoding with far-window `Hold / Shift` marginalization on the right.*

**15-second isomorphic 2-window, 16-state hand check (matching [`codes/kernels/g27_vap_turn_projection.py`](../codes/kernels/g27_vap_turn_projection.py) bit for bit):** Collapse 4 windows to 2 isomorphic windows (near $w_0$, far $w_1$; 4 bits = 16 states) with four non-zero probabilities:
- A holds throughout `(1,1)/(0,0)` = `0.10` (in $S_{\mathrm{hold}}$);
- B takes over cleanly `(0,0)/(1,1)` = `0.50` (in $S_{\mathrm{shift}}$);
- A finishes then B starts `(1,0)/(0,1)` = `0.20` (far window has B active, A silent → in $S_{\mathrm{shift}}$);
- Mutual silence `(0,0)/(0,0)` = `0.20` (excluded from conditional denominator).

Plugging into Eq. `(18-9)`: $P(S_{\mathrm{shift}}) = 0.50 + 0.20 = 0.70$, $P(S_{\mathrm{hold}}) = 0.10$, conditional sum $0.80$, giving $p_{\mathrm{shift}} = 0.70 / 0.80 = \mathbf{0.875}$ ($p_{\mathrm{hold}} = \mathbf{0.125}$)—a decisive turn handover.

Running `G27` on the **full 8-bit `256`-state** space (barge-in threshold `0.50`) confirms both conversational regimes cleanly:

| `G27` 256-State Verification Scenario | Probability Sum Check | Far-Window Shift $p_{\mathrm{shift}}$ | Backchannel-Hold Mass $p_{\mathrm{backchannel\_hold}}$ | Final Arbitration (Threshold `0.50`) |
|---|---:|---:|---:|---|
| **16-State Hand-Check Isomorphic Baseline** | `1.0000` | **`0.8750`** | — | Handover (exact match to hand-derived `7/8`) |
| **256-State · Brief Backchannel Overlap (`"mm-hmm"`)** | `1.0000` | **`0.0060`** | **`0.8849`** | **`triggers_barge_in = False`** (holds stream smoothly) |
| **256-State · Genuine Barge-In / Turn Takeover** | `1.0000` | **`0.9917`** | — | **`triggers_barge_in = True`** (yields floor decisively) |

<a name="sec-18-4-3"></a>

### 18.4.3 Semantic sVAD, Adaptive EOT, Four-Feature $S_{\mathrm{barge}}$, and Stuttering Accessibility

Production stacks fuse waveform-native prosody (`VAP` / `Smart-Turn v3`) with semantic completion (`sVAD` / `EOU`) into one composite end-of-turn score $p_{\mathrm{eot}} = w_{\mathrm{sem}}p_{\mathrm{sem}} + w_{\mathrm{pros}}p_{\mathrm{pros}}$, replacing fixed silence timers with an **adaptive endpointing window**:

$$
D_{\mathrm{end}}(p_{\mathrm{eot}}) = D_{\min} + \big(D_{\max} - D_{\min}\big)\,\big(1 - p_{\mathrm{eot}}\big)^{\gamma}, \qquad \gamma > 0 \tag{18-10}
$$

Here, $D_{\min}$ and $D_{\max}$ denote the minimum wait on clear completion and maximum patience on mid-thought pauses, while $\gamma > 1$ (typically `1.5–2.0`) bends the curve downward. Check integer parameters $D_{\min} = 200\ \mathrm{ms},\ D_{\max} = 1{,}200\ \mathrm{ms},\ \gamma = 2$: when $p_{\mathrm{eot}} = 1.0$ (complete syntax and falling pitch), wait shrinks to **`200 ms`**, matching human tempo; at $p_{\mathrm{eot}} = 0.5$, the quadratic curve tightens wait to **`450 ms`** (far snappier than linear `700 ms`); at $p_{\mathrm{eot}} = 0.0$ (`"Please change my flight to..."` missing its object), patience stretches to **`1,200 ms`** to protect thinking pauses (Figure 18-9).

![Figure 18-9: Fixed acoustic silence timers versus adaptive semantic/prosodic EOT endpointing ROC and latency trade-off curves](../figures_en/fig47_ch09_vad_vs_eot_roc.png)

*Figure 18-9 plots premature cut-in rates against response latency, showing how adaptive semantic/prosodic EOT breaks through the fixed-timer Pareto frontier.*

When user audio arrives while the assistant is in `SPEAK`, the state machine enters a **`DUAL` parallel observation state**. Two cheap physical hard gates filter non-speech first—**harmonicity $\eta_{\mathrm{harm}} < 0.35$** rejects coughs and desk knocks, while **near-field $\mathrm{SNR} < 3.0\ \mathrm{dB}$** rejects distant chatter. Passing frames are scored by a **four-feature barge-in index $S_{\mathrm{barge}}$** (default threshold `0.55`) separating backchannels from true cut-ins:

$$
S_{\mathrm{barge}} = 0.40\,\mathrm{clip}\!\left(\frac{D_{\mathrm{ov}} - 250}{350},\, 0,\, 1\right) + 0.25\,\mathrm{clip}\!\left(\frac{g_{\mathrm{onset}} - 6}{14},\, 0,\, 1\right) + 0.35\,\big(1 - p_{\mathrm{lex\text{-}bc}}\big) \tag{18-11}
$$

Here, $D_{\mathrm{ov}}$ denotes overlap duration (`ms`), $g_{\mathrm{onset}}$ is onset energy slope (`dB/100ms`), and $p_{\mathrm{lex\text{-}bc}} \in [0, 1]$ is the lexical backchannel prior. Running micro-toy [`codes/toys/toy07_duplex_collision.py`](../codes/toys/toy07_duplex_collision.py) (`--verify`) checks three anchor points identically: pure backchannel lower bound (`250 ms, 6 dB/100ms, p_bc = 1.0`) scores **`0.0`** (`HOLD`), midpoint (`425 ms, 13 dB/100ms, p_bc = 0.5`) scores **`0.5`**, and forceful barge-in upper bound (`600 ms, 20 dB/100ms, p_bc = 0.0`) scores **`1.0`** (`YIELD`). By contrast, a naive energy VAD reacting to a soft backchannel wrongly slashes assistant playback energy by **`22.4%`**. Figures 18-10 and 18-11 present the five-state FSM timeline and complete front-end control loop.

![Figure 18-10: Five-state full-duplex FSM (IDLE / LISTEN / WAIT / SPEAK / DUAL) across hesitation pauses, soft backchannels, and forceful barge-in](../figures_en/fig46_ch09_duplex_fsm_timeline.png)

![Figure 18-11: End-to-end full-duplex front-end perception and control stack (AEC3 / Schmitt VAD / Dual EOT / VAP / 5-State FSM / Self-Monitoring)](../figures_en/svg/svg_arch_ch09_duplex_control_stack.svg)

*Figures 18-10 and 18-11 unify the full control topology from AEC3, Schmitt VAD, and dual semantic/prosodic EOT/VAP through five-state FSM arbitration and the red urgent flush line.*

The table below catalogs leading open and industrial semantic sVAD, multimodal EOU, and interruption detectors by input modality, verifying hardware latency numbers and licensing boundaries:

| Semantic Endpoint / Interruption Component | Input Modality and Footprint | Measured Latency and Core Traits | License and Engineering Role |
|---|---|---|---|
| **`Smart-Turn v3`** (Daily, 2025) | Raw waveform (last `8 s` prosody, Whisper-Tiny 8M) | **INT8 ONNX (`~8 MB`) fast CPU `~9–12 ms`** (small core `~37 ms`), **FP32 ONNX (`~32 MB`) GPU `~1–5 ms`**; 23 languages with zero ASR delay | **`[Commercial Green]` BSD-2-Clause**, lightweight audio-native EOT benchmark |
| **`LiveKit Turn Detector`** (Generational) | **`v1`**: text-only `Qwen2.5-0.5B` ONNX (14 langs); **`v1.1 / v1.1-mini`**: audio prosody + text multimodal | `v1` CPU `50–160 ms`; `v1.1` multimodal fusion trims latency another **`15%–34%`** over text-only | **`[Conditional Yellow]` LiveKit framework license**, tightly coupled to LiveKit |
| **`TurnGPT`** (`arXiv:2010.10874`) | Dialogue text context Transformer | Foundational academic semantic turn-shift baseline; depends on streaming ASR accuracy | Research reference for semantic EOU evolution |
| **ASR-Free Lightweight LLM Detectors**<br>(`FD-VAD` / `Phoenix-VAD` / `FireRedChat` / `SID-Bench`) | Frozen acoustic encoder (WavLM / Zipformer) + `0.5B` LLM or target-speaker `pVAD` | Emits `Continue / Stop` and semantic barge-in directly without full ASR decoding; introduces timing-aware APT metrics | Frontier direction for low-latency ASR-free endpointing and speaker lock |
| **`TEN Turn Detection`** | Dialogue-stream classifier (`Qwen2.5-7B` lineage) | Predicts three-way `finished / unfinished / wait` turn status | **`[Conditional Yellow]` Non-OSI non-compete clause**, legal audit required |

**Accessibility safeguard: `1.4 s` silent-block protection for speakers who stutter.** Standard `600–700 ms` silence limits seem reasonable for fluent talkers, yet speakers who stutter routinely experience **`1.0–2.0 s` laryngeal silent blocks** before plosives—causing naive systems to cut off over `75%` of their turns right at onset. An inclusive engineering safeguard couples **incomplete syntax signals** with a **Stuttering Event Detector (SED)** trained on datasets like `SEP-28k` (`arXiv:2102.12394`): only when both fire together does the controller widen $\tau_{\max}$ in Eq. `(18-10)` dynamically to **`2,000 ms`**, snapping right back to `200 ms` on complete syntax—cutting premature cut-ins for stuttering users by over `90%` with negligible slowdown for fluent speakers.

With echo cancellation, transport, the 16-step chain, and VAP/sVAD arbitration all in place, let us examine them together under a **`2.40 s` millisecond duplex microscope**, backed by 10 stereo recordings and two interactive labs.

---

<a name="sec-18-5"></a>

## 18.5 `2.40 s` Millisecond Full-Duplex Microscope Walkthrough and Ten Stereo Field Clips (`rb_t6_01..10`)

![Figure 18-12: PBFDAF AEC3 echo cancellation with DTD freeze protection (left) and the 2.40 s full-duplex timeline microscope (right)](../figures_en/svg/svg_v3_v3_04_aec3_vap_2400ms.svg)

*Figure 18-12 dissects PBFDAF AEC3 with DTD step-size freezing (`ERLE > 25 dB`) on the left (Panel A), and steps through a `0.00 → 2.40 s` live full-duplex slice on the right (Panel B): `0.0–0.8 s` backchannel hold, `0.8–1.4 s` thinking pause, `1.4–1.6 s` `180 ms` true barge-in (BI), and `1.6–2.4 s` echo-free new turn.*

<a name="sec-18-5-1"></a>

### 18.5.1 Four-Track Millisecond Microscope on a `2.40 s` Flight-Rebooking Barge-In

Following Panel B of Figure 18-12, trace one `2.40 s` physical script exercising all four full-duplex tests in sequence. Over `0.00–0.80 s`, the assistant reads a booking confirmation over speakerphone while the traveler murmurs `"mm-hmm"` (**backchannel hold**), followed by a `0.80–1.40 s` mid-thought pause (**pause patience**). At `1.40–1.60 s`, the traveler cuts in urgently—`"Wait—change it to Wednesday!"`—demanding silence within **`180–200 ms`** (**barge-in yield**), before clean AEC protects the `1.60–2.40 s` new turn. Placing four representative duplex and cascaded families side by side makes every clock tick, control signal, and truncation point transparent:

| Physical Time and Event | **Moshi / PersonaPlex** (`80 ms` dual-stream lock-step) | **Freeze-Omni** (`200 ms` chunk bypass) | **MiniCPM-o 4.5** (`1,000 ms` TDM + sub-slice stop) | **LiveKit / Pipecat** (`20 ms` WebRTC cascade) |
|---|---|---|---|---|
| **`0.00–0.80 s`**<br>Speakerphone reply + soft `"mm-hmm"` | Edge AEC3 strips echo; `PersonaPlex` dual-source alignment suppresses oversensitivity (BC TOR `0.27`), keeping monologue streaming | Post-AEC3 encoder outputs soft/silent chunk; frozen Qwen2-7B 3-state head stays in "continue speaking" | Post-AEC3 clean ingress; `1 Hz` AV `<unit>` stays `<\|speak\|>` as brief backchannel stays under sub-slice stop threshold | Edge AEC3 + `-1 dBFS` limiter; `SPEAK→DUAL`, VAP gives $p_{\mathrm{shift}}\approx 0.01$ and $S_{\mathrm{barge}}=0.08<0.55$, sliding back to `SPEAK` |
| **`0.80–1.40 s`**<br>User thinking pause / breath | Dual-stream timing statistics and interaction alignment stay patient without falling-pitch completion cues | Streaming encoder accumulates hidden states while the 3-state head holds waiting state on incomplete context | Macro-slice window combines audio and context to hold `<\|listen\|>`, awaiting continuation | Acoustic VAD enters `WAIT`; adaptive EOT (Eq. 18-10) widens window to `900–1,200 ms` on low $p_{\mathrm{eot}}$ to prevent cut-in |
| **`1.40–1.60 s`**<br>Urgent barge-in `"Wait—change it to Wednesday!"` (`180 ms` BI) | Within 2–3 ticks (**`160–240 ms`**), inner monologue flips implicitly to `<PAD>` without external queue purging | Streaming encoder flags cut-in; 3-state head triggers **double-buffer read/write swap** at chunk boundary | Sub-slice `<\|interrupt\|>` breaks out of the `1,000 ms` macro-slice, halting `tts/t2w` threads immediately | `DUAL` passes thresholds, firing **6-queue atomic flush + `epoch+1` + `10 ms` cosine fade-out** (`~180–200 ms` stop) |
| **`1.60–2.40 s`**<br>Echo-free new turn and playback truncation | Listens and computes concurrently without ASR wait; `PersonaPlex` responds cleanly in ~**`170 ms`** with zero self-echo | Frozen text trunk retains full reasoning on `"change to Wednesday"`; chunk serialization makes onset slightly later | Next macro-slice enters Qwen3-8B KV; gate flips to `<\|speak\|>` and async vocoder starts in `~300–500 ms` | Client returns DAC `played_ms` to trim history; `Smart-Turn v3 / v1.1` tightens window to `200 ms` and launches reply |

Notice the **playback truncation reconciliation** at `t = 1.40 s`: a cloud Talker synthesizing at `5×` real time has already emitted `22` words covering `0.00–2.80 s`, yet the client's DAC hardware ring actually played only to `t = 1.58 s` (word `10`) before fading out. Writing all 22 words into cloud history causes severe hallucination when the user asks next, `"Wait, what was the refund fee you were about to mention?"` Only reading Step 15's exact `played_ms = 1,580 ms` against word timestamps and truncating at word `10` keeps cloud memory 100% synchronized with what the user actually heard.

<a name="sec-18-5-2"></a>

### 18.5.2 Ten-Clip Stereo Field Bench (`rb_t6_01..10`) and Interactive Micro-Simulators

To anchor this millisecond timeline in real auditory memory, the table below links all 10 **`64 kbps` stereo real recordings** in **`rb_t6_01..10`** (`assets/audio/real_bench/part2/`). All clips follow the strict convention **Left `Ch0` = user mic, Right `Ch1` = assistant playback** at shared export gain **`0.95242`**; wear properly oriented stereo headphones at low volume:

| Clip ID and Stereo Path (`Ch0` User / `Ch1` Assistant) | Duration / Shared Gain | Exact Scenario and Millisecond Listening Focus (`MANIFEST_REAL.json` Verified) |
|---|---|---|
| [`rb_t6_01_backchannel_hold_zh.ogg`](../assets/audio/real_bench/part2/rb_t6_01_backchannel_hold_zh.ogg) | `5.01 s` / `0.95242` | **Mandarin backchannel hold**: Left ear gives a `0.40 s` `"en-en"` at `1.55 s`; right ear finishes smoothly with zero stutter |
| [`rb_t6_02_backchannel_hold_en.ogg`](../assets/audio/real_bench/part2/rb_t6_02_backchannel_hold_en.ogg) | `5.01 s` / `0.95242` | **English backchannel hold**: Left ear inserts a `0.36 s` soft `"mm-hmm"` at `1.65 s`; right ear continues uninterrupted |
| [`rb_t6_03_bargein_yield_180ms_zh.ogg`](../assets/audio/real_bench/part2/rb_t6_03_bargein_yield_180ms_zh.ogg) | `5.21 s` / `0.95242` | **Mandarin `180 ms` barge-in yield**: Left ear cuts in firmly at `1.65 s`; right ear silences by `1.83 s` (`180 ms`) and replies `260 ms` after user ends |
| [`rb_t6_04_bargein_yield_200ms_en.ogg`](../assets/audio/real_bench/part2/rb_t6_04_bargein_yield_200ms_en.ogg) | `5.21 s` / `0.95242` | **English `200 ms` barge-in yield**: Left ear interrupts briskly at `1.55 s`; right ear stops at `1.75 s` (`200 ms`) and responds at `3.50 s` |
| [`rb_t6_05_thinking_pause_hold_en.ogg`](../assets/audio/real_bench/part2/rb_t6_05_thinking_pause_hold_en.ogg) | `5.61 s` / `0.95242` | **Thinking-pause patience**: Left ear pauses `0.95 s` (`2.00–2.95 s`) then finishes; right ear holds patiently until `4.60 s` |
| [`rb_t6_06_thinking_pause_premature_cutin.ogg`](../assets/audio/real_bench/part2/rb_t6_06_thinking_pause_premature_cutin.ogg) | `5.61 s` / `0.95242` | **Short-VAD premature cut-in counterexample**: On the same `0.95 s` pause, right ear jumps in at `2.35 s`, colliding hard at `2.95 s` |
| [`rb_t6_07_echo_leak_self_interrupt.ogg`](../assets/audio/real_bench/part2/rb_t6_07_echo_leak_self_interrupt.ogg) | `5.01 s` / `0.95242` | **No-AEC self-interruption counterexample**: Silent user mic leaks `+48 ms / -7.5 dB` echo, tripping right ear into two false self-stops |
| [`rb_t6_08_aec_clean_duplex_control.ogg`](../assets/audio/real_bench/part2/rb_t6_08_aec_clean_duplex_control.ogg) | `5.01 s` / `0.95242` | **Healthy AEC control**: `>20 dB` ERLE pushes left-channel residual below `-28 dB`, letting right ear finish cleanly with zero self-stops |
| [`rb_t6_09_overlap_turn_handover_zh.ogg`](../assets/audio/real_bench/part2/rb_t6_09_overlap_turn_handover_zh.ogg) | `5.41 s` / `0.95242` | **Natural micro-overlap handover (`-150 ms`)**: Right ear launches gently at `2.60 s`, `150 ms` before left ear completes at `2.75 s` |
| [`rb_t6_10_noisy_cafe_bargein_duplex.ogg`](../assets/audio/real_bench/part2/rb_t6_10_noisy_cafe_bargein_duplex.ogg) | `5.21 s` / `0.95242` | **Noisy cafe barge-in**: Left mic carries `+8 dB SNR` crowd babble; right ear ignores noise for `1.85 s`, then yields within `200 ms` of real speech |

Alongside those 10 field clips, the repository's 9-clip **`ch11`** deterministic stereo diagnostic bench isolates **TRP turn gaps, mid-turn hesitation cutoffs, backchannel holds, true barge-in yields, and echo self-interruption** on a fixed `3.20 s` timeline (`16 kHz` stereo, Left `Ch0` = user, Right `Ch1` = system; shared gains `0.923913` for `01–04` and `0.920656` for `05–09`). Wear stereo headphones and **lower your volume before playback** (clip 10, the PersonaPlex `440 Hz` sentinel, is covered in Chapter 19):

| Stereo WAV (`Ch0` User / `Ch1` System) | Duration / Shared Gain | Millisecond Contrast and Listening Focus (`ch11/audio/MANIFEST.json`) |
|---|---|---|
| [ch11_01_smooth_trp_200ms.wav](../codes/chapters/ch11/audio/ch11_01_smooth_trp_200ms.wav) | `3.20 s` / `0.923913` | **Crisp `200 ms` TRP handoff**: Left user speaks `[0.10–1.35 s]`; right system takes floor smoothly at `1.55 s` |
| [ch11_02_sluggish_vad_1200ms.wav](../codes/chapters/ch11/audio/ch11_02_sluggish_vad_1200ms.wav) | `3.20 s` / `0.923913` | **Sluggish `1,200 ms` fixed VAD**: After the same user turn, awkward silence drags until the right channel replies at `2.55 s` |
| [ch11_03_hesitation_premature_cutoff.wav](../codes/chapters/ch11/audio/ch11_03_hesitation_premature_cutoff.wav) | `3.20 s` / `0.923913` | **Premature hesitation cutoff**: User pauses `450 ms` mid-turn (`0.90–1.35 s`); right system hijacks the floor early at `1.20 s` |
| [ch11_04_hesitation_eot_hold.wav](../codes/chapters/ch11/audio/ch11_04_hesitation_eot_hold.wav) | `3.20 s` / `0.923913` | **Semantic EOT hold**: On the exact same `450 ms` hesitation, right system holds `WAIT` and replies cleanly at `2.50 s` |
| [ch11_05_backchannel_through_dual.wav](../codes/chapters/ch11/audio/ch11_05_backchannel_through_dual.wav) | `3.20 s` / `0.920656` | **Backchannel in `DUAL` state**: Right system speaks fluently `[0.15–2.95 s]` while left user inserts a soft `320 ms` cue (`1.10–1.42 s`) |
| [ch11_06_backchannel_false_halt.wav](../codes/chapters/ch11/audio/ch11_06_backchannel_false_halt.wav) | `3.20 s` / `0.920656` | **Naive VAD false halt**: The same soft `320 ms` backchannel trips raw energy VAD, stalling the right channel across `1.18–2.15 s` |
| [ch11_07_true_bargein_yield.wav](../codes/chapters/ch11/audio/ch11_07_true_bargein_yield.wav) | `3.20 s` / `0.920656` | **Decisive barge-in yield**: Left user interrupts across `1.30–2.45 s`; right system yields in `150 ms` (`1.45 s`) and responds at `2.65 s` |
| [ch11_08_echo_self_interrupt_loop.wav](../codes/chapters/ch11/audio/ch11_08_echo_self_interrupt_loop.wav) | `3.20 s` / `0.920656` | **No-AEC echo self-interrupt**: Right playback leaks at `-8 dB` delay into `Ch0`, triggering repeated self-interrupt stutters |
| [ch11_09_aec_clean_bargein.wav](../codes/chapters/ch11/audio/ch11_09_aec_clean_bargein.wav) | `3.20 s` / `0.920656` | **NLMS-AEC clean barge-in**: Adaptive filtering reaches `32.38 dB` ERLE, preventing false stops until real barge-in at `1.65 s` |

After listening to all 10 stereo clips, explore both interactive tools embedded below:
- **Lab 4 (Full-Duplex Barge-In, V2V Latency Waterfall, and Three-Track Billing Workbench)**: Toggle between "Cascaded Pipeline (1150 ms)" and "Native Full-Duplex (320 ms)", compare three endpoint presets ("Default Silence VAD 300 ms", "FireRedVAD 160 ms", "Parakeet-Realtime-EOU 120 ms"), sweep `VAD Silence Wait` and `Network RTT`, and enable the cafe-noise + backchannel counterexample to watch `SPEAK → DUAL → ROLLBACK` transitions live.
- **Sim-18 (5-Architecture Full-Duplex Timeline Microscope)**: Across `t = 0–3,200 ms`, switch between the "Backchannel Hold", "True Barge-In Yield", and "Echo Self-Interrupt Defense" stereo scenarios, compare 6 architecture tracks, and sweep `Barge-In Threshold θ_barge`, `AEC Residual Echo`, `Network Jitter (ms)`, and the time cursor (or step in `±80 ms` ticks and test the three quick counterexamples).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1&amp;lang=en" data-sim-title="Lab 4 Interactive Micro-Simulator: Full-Duplex Barge-In, V2V Latency Waterfall, and Three-Track Billing Workbench">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 4 Full-Duplex Barge-In and V2V Latency Waterfall Workbench
      <span class="sim-embed-sub">Compare cascaded vs. native duplex, switch 3 VAD/EOU presets, sweep silence wait and RTT, and inspect 5-state FSM transitions under cafe backchannels</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim18_duplex_timeline_microscope.html?embed=1&amp;lang=en" data-sim-title="Sim-18 Interactive Micro-Simulator: 5-Architecture Full-Duplex Timeline Microscope (t = 0-3.2 s)">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-18 5-Architecture Full-Duplex Timeline Microscope
      <span class="sim-embed-sub">Switch backchannel, barge-in, and echo-defense scenarios, tune θ_barge, AEC residual, and network jitter, and step ±80 ms across 6 architecture lanes</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim18_duplex_timeline_microscope.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-18-5-3"></a>

### 18.5.3 Five-Dimension Pareto Frontier and Unified Four-Axis Lens for Chapters 19–20

Never judge a full-duplex system by one isolated number: a mute model that never speaks achieves a perfect `0.00` pause cut-in rate ($\mathrm{Pause\ TOR}$) while failing completely at turn handover. Full-duplex evaluation therefore locks a **five-dimension Pareto frontier** where mutually constraining axes block metric gaming:

| Evaluation Dimension | Core Metric and Direction | Single-Metric Gaming Trap (Without Other Four Axes) | Healthy Engineering Baseline |
|---|---|---|---|
| **1. Pause Restraint** | $\mathrm{Pause\ TOR}\ (\downarrow)$ | Setting infinite silence waits or staying mute games this to `0.00` | `< 0.25` (without hurting takeover) |
| **2. Smooth Handover** | $\mathrm{Smooth\ Turn\ TOR}\ (\uparrow)$ | Jumping in on every `100 ms` silence inflates takeover blindly | `> 0.85` |
| **3. Backchannel Grace** | $\mathrm{BC\ TOR}\ (\downarrow)$ / $\mathrm{BC\ Resumption}\ (\uparrow)$ | Ignoring all short ingress audio also kills crisp one-word `"Stop!"` commands | `BC TOR < 0.20`, `Resumption > 90%` |
| **4. Latency Agility** | Turn gap $\Delta_{\mathrm{turn}}\ (\downarrow)$ / stop $\Delta_{\mathrm{int}}\ (\downarrow)$ | Skipping semantic checks for raw energy cut-in lowers latency but spikes false stops | $\Delta_{\mathrm{turn}} \le 350\ \mathrm{ms}$, $\Delta_{\mathrm{int}} \le 200\ \mathrm{ms}$ |
| **5. Post-Barge-In Coherence** | Semantic coherence (`0–5`, $\uparrow$) | Tightly coupled voice tuning yields fast stops yet loses context (`< 1.0`) | `>= 3.8 / 5.0` (strong Thinker preserved) |

![Figure 18-PF-106: Original Delayed Streams Modeling diagram (Zeghidour et al., 2025, arXiv:2509.08753, Fig. 1, CC BY-NC-SA 4.0 unmodified) for aligned streaming ASR and TTS multi-stream modeling](../figures/papers/tier1/PF-106.png)

*Figure 18-PF-106 is adapted verbatim from Zeghidour et al. (2025, `arXiv:2509.08753`, Fig. 1; license `CC BY-NC-SA 4.0`, preserved unaltered on its original white background). The upper panel shifts the ASR text stream by a fixed 2-step delay behind the audio stream using `[pad]` and `[word]` alignment tokens; the lower panel coordinates action, audio, and text streams on the same lock-step physical grid—laying the sequence-modeling foundation for native dual-stream full-duplex systems such as `Moshi` in Chapter 19.*

Finally, we establish a **four-axis comparative lens** carried consistently through Chapters 19 and 20 across every native full-duplex model and production framework. First, it tracks **acoustic capture and sync ticks** (`80 ms` lock-step, `200 ms` chunks, `1,000 ms` TDM, or `20 ms` cascade) alongside **auditory representation and backbone entry** (Split-RVQ, continuous projection, or frozen-trunk bypass). Second, it pairs **floor arbitration and rollback** (implicit `<PAD>`, 3-state double-buffer flip, or 6-queue `played_ms` truncation) with **multi-stage training and data-mix causality**. Chapter 19 applies this lens first to native parallel dual-stream and single-stream TDM architectures.

---

<a name="sec-18-6"></a>

## 18.6 Chapter Self-Check and Core Exercises

> **Standalone Solution Isolation**: Only Layer-1 problem statements and kernel verification hooks are listed below; complete derivations and reference solutions live in the companion workbook (`exercises_en/18_full-duplex-16step-webrtc-svad.md`, published in the Vol.7 standalone workbook).

<div id="q-e18-01"></div>

1. **`E18-01` (4-Step Speakerphone Triage and Three Production Black Boxes)**: A team builds a WebRTC voice assistant and hits two bugs: (1) on laptop Chrome speakerphone, the AI cuts itself off after two syllables; (2) on 4G mobile, pressing stop leaves nearly `500 ms` of stale speech playing. Using `§18.1.1` and `§18.1.3` (Steps 05/09, 07/13, and cross-stage 10–15 control), diagnose each root cause and specify concrete fixes.

<div id="q-e18-02"></div>

2. **`E18-02` (Human `200 ms` Pre-Planning Paradox and `62.5 ppm` Clock Drift)**: Using Eq. `(18-1)`, if planning plus vocal startup requires `520 ms`, how many milliseconds of concurrent lead are needed to match the `200 ms` modal human gap? Using Eq. `(18-2)`, if a USB mic drifts `100 ppm` relative to a `48 kHz` speaker, compute cumulative time drift (`ms`) after `2 minutes` and the equivalent tap drift inside a `16 kHz` AEC filter.

<div id="q-e18-03"></div>

3. **`E18-03` (PBFDAF `2B` Overlap-Save Linear Convolution and Complexity Ledger)**: Hand-verify the difference between `2`-point circular convolution and `4`-point Overlap-Save for $B = 2$, $\mathbf{x} = [2, 1]$, and $\mathbf{h} = [1, 3]$. Then use Eq. `(18-4)` to compare compute and algorithmic delay between PBFDAF (`B = 64, P = 16`, `L = 1,024`) and time-domain NLMS, confirming float64 precision via `g26_pbfdaf_aec_dtd.py::overlap_save_linear_conv`.

<div id="q-e18-04"></div>

4. **`E18-04` (Double-Talk Divergence Hand Check and Geigel DTD Freeze)**: Take a 1-tap echo path $h = 0.4$, constant far-end $x = 1.0$, $\mu = 0.5$, and $w_0 = 0$. Compute $w_1, w_2$ over two single-talk steps. When near-end speech $s_3 = 1.6$ arrives at step 3, calculate both unfrozen $w_3$ and Geigel-frozen $w_3$ ($\theta_{\mathrm{dtd}} = 0.6$), then compare ERLE divergence in `g26_pbfdaf_aec_dtd.py::run_demo`.

<div id="q-e18-05"></div>

5. **`E18-05` (Three TCP Loss Regimes and WebRTC Downgrade Traps)**: At `20 ms` packets and `RTT = 80 ms`, explain the distinct latency mechanics of isolated single loss, tail loss (RACK-TLP), and a `250 ms` wireless blackout, showing how Linux `TCP_RTO_MIN = 200 ms` plus exponential backoff creates a `600 ms` blackout. Explain why blocking UDP at a corporate firewall can silently reintroduce head-of-line blocking inside WebRTC.

<div id="q-e18-06"></div>

6. **`E18-06` (Acoustic VAD Hangover Off-by-One and Adaptive EOT Curvature)**: At VAD hop $H_{\mathrm{ms}} = 16\ \mathrm{ms}$, what minimum hangover $N_{\mathrm{hang}}$ bridges a `320 ms` pause safely under Eq. `(18-8)` and the off-by-one rule? Next, with $D_{\min} = 180\ \mathrm{ms}$ and $D_{\max} = 1{,}180\ \mathrm{ms}$, compute adaptive wait times at $p_{\mathrm{eot}} \in \{0.0, 0.5, 0.8, 1.0\}$ for both $\gamma = 1$ and $\gamma = 2$.

<div id="q-e18-07"></div>

7. **`E18-07` (16-State VAP Marginalization and 256-State Backchannel Hold)**: In an isomorphic 2-window, 16-state VAP model, non-zero probabilities are hold `(1,1)/(0,0) = 0.30`, near-window backchannel hold `(1,1)/(1,0) = 0.40`, shift `(1,0)/(0,1) = 0.10`, and mutual silence `(0,0)/(0,0) = 0.20`. Compute $p_{\mathrm{shift}}$, $p_{\mathrm{hold}}$, and $p_{\mathrm{backchannel\_hold}}$ via Eq. `(18-9)` and cross-check with `g27_vap_turn_projection.py::vap_marginal_shift_prob`.

<div id="q-e18-08"></div>

8. **`E18-08` (Four-Feature $S_{\mathrm{barge}}$ and Stuttering Accessibility Hold)**: Using Eq. `(18-11)` and physical hard gates, score and decide three concurrent events: (1) cough impact ($\eta_{\mathrm{harm}} = 0.20$); (2) soft backchannel (`280 ms, 7 dB/100ms, p_bc = 0.90`); and (3) urgent cut-in (`500 ms, 18 dB/100ms, p_bc = 0.05`). Verify boundary anchors via `toy07_duplex_collision.py --verify` and specify a dynamic `2,000 ms` stuttering hold transition combining incomplete syntax with SED.

<div id="cap-18"></div>

- **System Design Capstone `CAP-18` (Full-Duplex Real-Time Voice Gateway for Conference Speakerphones and Lossy 4G Mobile)**: A deployed collaboration voice assistant receives two chronic complaints: (1) conference rooms pairing a USB mic with TV speakers begin self-interrupting three minutes into calls; (2) subway 4G users hear `0.5 s` of leftover speech after shouting `"Stop!"` and trigger false stops whenever they murmur `"mm-hmm"`. Using this chapter's 16-step millisecond chain, design an end-to-end remediation covering clock-drift/AEC3/soft-limiter defenses, WebRTC + TURN/UDP downgrade monitoring, stateful cloud resampling and `20 ms` RTP pacing, VAP + sVAD + four-feature $S_{\mathrm{barge}}$ thresholds, 6-queue atomic flush with `epoch` versioning, and a stereo pre-release regression gate covering all ten `rb_t6_01..10` scenarios.

---

## Further Reading and Core References

1. **Human Turn-Taking Physics and Voice Activity Projection (VAP)**: Stivers, T. et al. (2009), *Universals and cultural variation in turn-taking in conversation* (*PNAS*, 106(26)); Levinson, S. C. (2016), *Turn-taking in human communication — origins and implications for language processing* (*Trends in Cognitive Sciences*); Ekstedt, E. & Skantze, G. (2020), *TurnGPT* (`arXiv:2010.10874`); Ekstedt, E. & Skantze, G. (2022), *Voice Activity Projection: Self-supervised Learning of Turn-taking Events* (`arXiv:2205.09812`).
2. **Acoustic Echo Cancellation (AEC / PBFDAF) and Accessibility Disfluency Detection**: Sridhar, K. et al. (2021), *ICASSP 2021 Acoustic Echo Cancellation Challenge* (`arXiv:2009.04972`); Westhausen, N. L. & Meyer, B. T. (2021), *Acoustic Echo Cancellation with the Dual-Signal Transformation LSTM Network (DTLN-aec)* (`arXiv:2010.14337`); Lea, C. et al. (2021), *SEP-28k: A Dataset for Stuttering Event Detection* (`arXiv:2102.12394`).
3. **Real-Time Acoustic/Semantic Endpointing and Full-Duplex Bridges**: *FireRedASR2S / FireRedVAD* (`arXiv:2603.10420`); Défossez, A. et al. (2024), *Moshi* (`arXiv:2410.00037`); *MiniCPM-o 4.5* (`arXiv:2604.27393`); IETF RFC 6298 (*Computing TCP's Retransmission Timer*), RFC 8985 (*The RACK-TLP Loss Detection Algorithm for TCP*), RFC 4733 (*RTP Payload for DTMF Digits*).
