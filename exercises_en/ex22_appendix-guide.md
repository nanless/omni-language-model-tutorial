# Workbook: Appendix B: Study Paths, Field Map, Fault Triage & Projects

🌐 [简体中文](../exercises/ex22_appendix-guide.md) ｜ **English**

> Standalone zero-GPU exercises and step-by-step solutions for [Appendix B: Study Paths, Field Map, Fault Triage & Projects](../chapters_en/22_appendix-guide.md) (**12** exercises: `E22-01–E22-12`). In Edition 2.0, exercises are separated from the core text into Volume III.
>
> - **Back to chapter**: [Appendix B: Study Paths, Field Map, Fault Triage & Projects](../chapters_en/22_appendix-guide.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check appendix_b`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run appendix_b --list`

---

## 22.4 Twelve Cross-Chapter Engineering Diagnostics & Capstone Blueprint (E22-01–E22-12)

This section provides 12 cross-chapter engineering diagnostics (2 per layer across L1–L6), all deterministically verified by [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py) and exposed through [`scripts/omni_lab.py`](../scripts/omni_lab.py):

- **Run any single exercise 1:1**: Execute `.venv/bin/python scripts/omni_lab.py run E22-01 --trace --lang en` (equivalent to `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --exercise E22-01 --trace --lang en`), strictly 1:1 with `E22-01..E22-12`.
- **Run any composite on-call triage card**: Execute `.venv/bin/python scripts/omni_lab.py run C01 --trace --lang en` (equivalent to `--triage-card C01 --trace --lang en`); the 8 cards map as `C01→01/02`, `C02→03/04`, `C03→05/06`, `C04→07/08`, `C05→09`, `C06→10`, `C07→11`, and `C08→12` plus the 12-case master triage suite.
- **Listing behavior**: Running `omni_lab.py run appendix_b --list --lang en` shows the backwards-compatible 8-card catalog (with the 8-card-to-12-exercise map appended); pass `--triage-card --list --lang en` for the pure `C01..C08` index.

| Exercise Tier | Chapter Exercise (`--exercise` 1:1) | On-Call Card (`--triage-card`) | Core Diagnostic Theme & Cross-Chapter Span |
|---|---|---|---|
| **[T1 Warmup]** | [E22-01](#e22-01), [E22-02](#e22-02), [E22-08](#e22-08) | `C01` (`01/02`), `C04` (`08`) | AEC residual echo power, HFP/PSTN fricative wall, TTS WER-vs-MOS scissors |
| **[T2 Derivation]** | [E22-04](#e22-04), [E22-05](#e22-05), [E22-07](#e22-07), [E22-09](#e22-09), [E22-12](#e22-12) | `C02` (`04`), `C03` (`05`), `C04` (`07`), `C05` (`09`), `C08` (`12`) | Complementary Hann OLA, TMRoPE drift, GRPO collapse & CoT, phantom fencing, $O(K^2)$ billing |
| **[T3 Experiment]** | [E22-03](#e22-03), [E22-06](#e22-06), [E22-10](#e22-10) | `C02` (`03`), `C03` (`06`), `C06` (`10`) | Tonal cents RMSE, 15-min sliding KV/RoPE shift, 5-stage tail variance decomposition |
| **[T4 System]** | [E22-11](#e22-11) | `C07` (`11`) | H100 bandwidth concurrency ceiling & 3-subsystem heterogeneous mixed precision |

<a name="sec-22-4-1"></a>

### 22.4.1 Layer 1–Layer 3 Cross-Chapter Diagnostics (E22-01–E22-06)

<a id="e22-01"></a>

#### E22-01: `[T1 Warmup]` Layer 1 · Client AEC Bypass Self-Interruption & Upstream Preemption

**Problem**: Downlink speaker reference power is $P_{\mathrm{ref}} = 1.0$ ($0\ \mathrm{dB}$) and uplink VAD threshold is $\theta_{\mathrm{vad}} = 0.05$ ($-13\ \mathrm{dB}$). Using Eq. `(22-1)`, compare residual echo power $P_{\mathrm{echo}}$ under healthy AEC ($\mathrm{ERLE}=24\ \mathrm{dB}$) vs. browser bypass ($\mathrm{ERLE}=3\ \mathrm{dB}$). If telemetry simultaneously flags a `60%` false backchannel interruption rate, which layer must the triage engine lock?

<details>
<summary>Hint</summary>

- **Key handle**: Power decays by $10^{-\mathrm{ERLE}/10}$—every 10 dB drops power 10×, while 3 dB cuts power only in half.
- **Common pitfall**: Jumping straight to L5 VAD thresholds on a 60% false-interrupt alert; by Fig. 84(a) and L1 hard preemption, clear physical echo first.

</details>

<details>
<summary>Key Step</summary>

Healthy AEC gives $P_{\mathrm{echo}} = 10^{-2.4} \approx 0.003981 < 0.05$ (no VAD trigger); bypassed AEC gives $P_{\mathrm{echo}} = 10^{-0.3} \approx 0.501187 > 0.05$ (over 10× threshold, triggering continuous self-barge-in).

</details>

<details>
<summary>Final Answer</summary>

Upstream physical hard preemption locks root cause to `L1_ACOUSTIC_CLIENT / AEC_REFERENCE_BYPASS`. Verify with `omni_lab.py run E22-01 --trace --lang en` or `run C01 --trace --lang en`.

</details>

<a id="e22-02"></a>

#### E22-02: `[T1 Warmup]` Layer 1 · Bluetooth HFP & PSTN 3.4 kHz Fricative Energy Wall

**Problem**: Construct a $24\ \mathrm{kHz}$ test utterance with vowel peaks at $400 / 1{,}200\ \mathrm{Hz}$ and voiceless fricative peaks at $5{,}200 / 6{,}400\ \mathrm{Hz}$. Using Eq. `(22-1)`, compute the $4.0\text{–}7.5\ \mathrm{kHz}$ fricative energy retention ratio $\eta_{\mathrm{fric}}$ across WebRTC ($24\ \mathrm{kHz}$), mSBC ($16\ \mathrm{kHz}$), and HFP/PSTN G.711 ($3.4\ \mathrm{kHz}$).

<details>
<summary>Hint</summary>

- **Key handle**: Compare the fricative band $[4.0, 7.5]\ \mathrm{kHz}$ against each channel's effective cutoff (12 / 7.0 / 3.4 kHz).
- **Common pitfall**: Mistaking 8 kHz sample rate for 8 kHz usable bandwidth—G.711 stops strictly at 3.4 kHz.

</details>

<details>
<summary>Key Step</summary>

| Audio Transport Link | Effective Bandwidth Limit | $4.0\text{–}7.5\ \mathrm{kHz}$ Fricative Retention | Perceptual & ASR Impact |
|---|---|---|---|
| WebRTC Fullband ($24\ \mathrm{kHz}$) | $12.0\ \mathrm{kHz}$ | $100.00\%$ | Voiceless fricatives fully intact |
| Bluetooth mSBC ($16\ \mathrm{kHz}$) | $7.0\text{–}8.0\ \mathrm{kHz}$ | $99.94\%$ | High-frequency fricatives nearly preserved |
| Bluetooth HFP / PSTN ($8\ \mathrm{kHz}$) | $3.4\ \mathrm{kHz}$ | $0.00\%$ | `/s, f, sh/` wiped completely to zero |

</details>

<details>
<summary>Final Answer</summary>

The $3.4\ \mathrm{kHz}$ cutoff sits strictly below $4.0\ \mathrm{kHz}$, zeroing fricative energy completely and triggering `L1_ACOUSTIC_CLIENT / HFP_OR_PSTN_NARROWBAND`.

</details>

<a id="e22-03"></a>

#### E22-03: `[T3 Experiment]` Layer 2 · Ultra-Low-Bitrate Single-Codebook Tonal $f_0$ Collapse

**Problem**: Let $u=n/19$ ($n=0,\ldots,19$), with Mandarin Tone 1 (55), Tone 2 (35), Tone 3 (214), and Tone 4 (51) $f_0$ contours ($\mathrm{Hz}$) given by $220$, $150+85u$, $165-65\sin(\pi u)+15u$, and $250-120u$ (80-point mean $\bar f_0\approx 183.9446\ \mathrm{Hz}$). A 1-codebook bottleneck reconstructs $0.85\bar f_0 + 0.15 f_0$. Using Eq. `(22-2)`, compare 1-codebook vs. Split-RVQ in $\mathrm{RMSE}_{\mathrm{cents}}$, error ratio, and 4-tone self-match count (single run `--exercise E22-03 --lang en` or `omni_lab.py run E22-03 --trace --lang en`; L2 card `--triage-card C02 --lang en`).

<details>
<summary>Hint</summary>

- **Key handle**: Recall [Chapter 3 `E03-20`](ex03_neural-codecs-tokenizers.md#e03-20). One semitone is 100 cents and one octave is 1,200 cents; flattening contours destroys slope discrimination.
- **Common pitfall**: Checking only English WER/UTMOS while missing Mandarin tone confusions.

</details>

<details>
<summary>Key Step</summary>

| Codec Architecture | Pitch Error $\mathrm{RMSE}_{\mathrm{cents}}$ | Relative Error Ratio | 4-Tone Template Self-Match |
|---|---|---|---|
| 1-Codebook Semantic Bottleneck | $357.96\ \mathrm{cents}$ | $16.80\times$ | $2 / 4$ (severe tone confusion) |
| Split-RVQ Acoustic Fidelity | $21.31\ \mathrm{cents}$ | $1.00\times$ | $4 / 4$ (clean separation) |

</details>

<details>
<summary>Final Answer</summary>

Single-codebook error hits $357.96\ \mathrm{cents}$ (~3.6 semitones), misclassifying two tones at $16.80\times$ the Split-RVQ error ($21.31\ \mathrm{cents}$) and firing `L2_FRONTEND_CODEC_VOCODER / CODEC_TONAL_F0_COLLAPSE` (note: template self-matching is a diagnostic proxy, not a human perceptual threshold).

</details>

<a id="e22-04"></a>

#### E22-04: `[T2 Derivation]` Layer 2 · Streaming Vocoder Chunk Click & Complementary Hann OLA

**Problem**: A $24\ \mathrm{kHz}$ streaming vocoder splices $80\ \mathrm{ms}$ ($1{,}920$-sample) chunks statelessly with a $180^\circ$ phase flip ($+0.85 \to -0.85$) at the seam. Compute naive step size and $\mathrm{Click}_{\mathrm{dB}}$ via Eq. `(22-2)`, then compare against a $10\ \mathrm{ms}$ ($240$-sample) complementary Hann window ($w_{\mathrm{in}}[n]=\sin^2(\frac{\pi n}{2L_{\mathrm{ola}}}),\ w_{\mathrm{out}}+w_{\mathrm{in}}\equiv 1$) in max step, reduction factor, and excess step dB.

<details>
<summary>Hint</summary>

- **Key handle**: Naive jump is $1.70$ and amplitude dB uses $20\log_{10}(1.70)$; complementary Hann OLA spreads the transition smoothly over 240 samples.
- **Common pitfall**: Using $10\log_{10}$ on amplitude differences, which underreports `+2.30 dB`.

</details>

<details>
<summary>Key Step</summary>

Hard splicing yields $|\Delta y_{\mathrm{naive}}| = 1.7000 \implies \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}(1.70) \approx +4.61\ \mathrm{dB}$.

</details>

<details>
<summary>Final Answer</summary>

Applying 10 ms complementary Hann OLA lowers max seam step to $0.04697$ (a $36.19\times$ reduction), with excess step above a continuous sine wave at $-54.04\ \mathrm{dB}$. Triggers `L2_FRONTEND_CODEC_VOCODER / VOCODER_CHUNK_BOUNDARY_CLICK`.

</details>

<a id="e22-05"></a>

#### E22-05: `[T2 Derivation]` Layer 3 · Multi-Stream Delay Pattern & 3D TMRoPE Clock Drift Budget

**Problem**: (1) At $f_r = 12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/step), $Q = 8$, and $4.0\ \mathrm{s}$ (50 frames), compare MusicGen staircase delay ($\Delta_q=q-1$) vs. Moshi 1-step delay in extra latency and total steps. (2) On a $40\ \mathrm{ms}$ grid with $2\ \mathrm{FPS}$ video (10 frames over 5 s), use Eq. `(22-3)` to compare flooring (12 ticks/frame) vs. rounding against EBU R37 (`60 ms`).

<details>
<summary>Hint</summary>

- **Key handle**: Staircase delay lags the final codebook by $Q-1=7$ steps; flooring loses 0.5 tick (`20 ms`) every frame, accumulating linearly across 9 intervals to 180 ms.
- **Common pitfall**: Treating per-frame 20 ms flooring error as zero-mean jitter instead of systematic drift.

</details>

<details>
<summary>Key Step</summary>

(1) MusicGen adds $7\times 80 = 560.0\ \mathrm{ms}$ (57 total steps); Moshi cuts extra delay to $80.0\ \mathrm{ms}$. (2) Eq. `(22-3)` gives frame-9 skew $\Delta t_{\mathrm{skew}}(9) = 20 \times 9 = 180.0\ \mathrm{ms} > 60\ \mathrm{ms}$.

</details>

<details>
<summary>Final Answer</summary>

Flooring breaches EBU R37 by 3× within 5 s, whereas rounding wall-clock timestamps caps error at half a tick ($20.0\ \mathrm{ms}$). Triggers `L3_BACKBONE_KV_TMROPE / TMROPE_MULTICLOCK_DRIFT`.

</details>

<a id="e22-06"></a>

#### E22-06: `[T3 Experiment]` Layer 3 · Long-Call Dual-Stream KV Budget & Sliding-Window RoPE Shift

**Problem**: A 7B GQA backbone ($L_{\mathrm{lyr}}=32, n_{\mathrm{kv}}=8, d_k=128$, FP16, `128 KiB`/token) runs a $15\ \mathrm{min}$ ($900\ \mathrm{s}$) call. (1) Compute KV VRAM (`GiB`) at $50\ \mathrm{Hz}$ vs. $12.5\ \mathrm{Hz}$. (2) With $\theta_{\mathrm{base}}=10^6$, original key at `3,600` and query at `3,999` (lag `399`), evict 500 old tokens and compare dot-product error with vs. without `-500` suffix RoPE shifting.

<details>
<summary>Hint</summary>

- **Key handle**: Divide KiB by $1024^2$ for binary `GiB`; after dropping 500 keys, shift surviving indices by `-500` to preserve relative lag `399`.
- **Common pitfall**: Dividing by $10^6$ for `GiB`, or evicting KV entries without calling `seq_add(-500)`.

</details>

<details>
<summary>Key Step</summary>

$$
\mathrm{KV}_{50\ \mathrm{Hz}} = \frac{900 \times 50 \times 128}{1024^2} \approx 5.4932\ \mathrm{GiB}, \qquad \mathrm{KV}_{12.5\ \mathrm{Hz}} = \frac{5.4932}{4} \approx 1.3733\ \mathrm{GiB}.
$$

</details>

<details>
<summary>Final Answer</summary>

Running at 12.5 Hz slashes KV memory $4\times$. Applying `-500` suffix RoPE shift (key `3,100`, query `3,499`) preserves the dot product to machine precision; skipping the shift distorts attention by $1.9429$ and fires `L3_BACKBONE_KV_TMROPE / KV_PRESSURE_OR_ROPE_SHIFT_BUG`.

</details>

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en&embed=1" data-sim-title="Lab 2 Micro-Simulator: Multi-Stream Delay Pattern & 3D TMRoPE Clock Drift">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 2 Paired with Triage Card C03 — Delay Pattern & 3D TMRoPE Drift
      <span class="sim-embed-sub">Match E22-05 and E22-06: toggle MusicGen vs. Moshi delay offsets and watch 40 ms integer flooring breach EBU R37 lip-sync bounds</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-22-4-2"></a>

### 22.4.2 Layer 4–Layer 6 Cross-Chapter Diagnostics (E22-07–E22-12)

<a id="e22-07"></a>

#### E22-07: `[T2 Derivation]` ★ Layer 4 · Audio-CoT Attention Dilution & GRPO Zero-Variance Collapse

**Problem**: (1) With GRPO group size $G=8$, use Eq. `(22-4)` to compute zero-variance collapse rates on balanced ($p=0.50$) vs. skewed ($p=0.95$) prompts. (2) For $N_{\mathrm{aud}}=100$ audio tokens, compute baseline audio attention share $\alpha_{\mathrm{aud}}$ at short ($L_{\mathrm{cot}}=40$) vs. long ($L_{\mathrm{cot}}=900$) reasoning chains and identify the fault code.

<details>
<summary>Hint</summary>

- **Key handle**: Zero variance occurs iff all $G$ rollouts pass ($p^G$) or all fail ($(1-p)^G$); uniform share is $N_{\mathrm{aud}}/(N_{\mathrm{aud}}+L_{\mathrm{cot}})$.
- **Common pitfall**: Dropping the all-fail term $(1-p)^G$, which halves the result at $p=0.50$.

</details>

<details>
<summary>Key Step</summary>

$P_{\mathrm{collapse}}(0.50, 8) = 2\times 0.5^8 \approx 0.78\%$; $P_{\mathrm{collapse}}(0.95, 8) = 0.95^8 + 0.05^8 \approx 66.34\%$.

</details>

<details>
<summary>Final Answer</summary>

Difficulty skew zeroes advantages on nearly two-thirds of groups, while audio attention share drops from $100/140 \approx 71.43\%$ to $100/1000 = 10.00\%$, firing `L4_ALIGNMENT_RL_HALLUCINATION / GRPO_ZERO_VARIANCE_COLLAPSE`.

</details>

<a id="e22-08"></a>

#### E22-08: `[T1 Warmup]` ★ Layer 4 · TTS Single-Metric Reward Hacking & Red Line 2 Alert

**Problem**: A TTS RL run optimizes offline frozen-ASR WER alone: WER improves from $17.73\%$ to $2.87\%$, while human blind prosody MOS falls from $4.15$ to $3.27$. Compute both deltas and explain the Red Line 2 trigger and fix.

<details>
<summary>Hint</summary>

- **Key handle**: Subtract baseline from post-RL scores to expose the diverging proxy-vs-human scissors gap.
- **Common pitfall**: Auto-shipping checkpoints from an offline WER dashboard without blind prosody gates.

</details>

<details>
<summary>Key Step</summary>

$\Delta\mathrm{WER} = 2.87\% - 17.73\% = -14.86\ \mathrm{pp}$, while blind MOS drops by $\Delta\mathrm{MOS} = 0.88$ points.

</details>

<details>
<summary>Final Answer</summary>

Because $\Delta\mathrm{WER} < -3.0\ \mathrm{pp}$ while prosody drops $> 0.35$, Red Line 2 fires `L4_ALIGNMENT_RL_HALLUCINATION / REWARD_HACKING_PROSODY_COLLAPSE`. Fix by adding composite prosody/emotion rewards, tightening KL anchoring, and gating launches on blind tests.

</details>

<a id="e22-09"></a>

#### E22-09: `[T2 Derivation]` ★ Layer 5 · Phantom Context Rollback & `TaskLedger` Generation Fencing

**Problem**: (1) Streaming TTS synthesizes ahead at $\mathrm{RTF}_{\mathrm{tts}}=0.15$ and the user barges in at $t_{\mathrm{barge}}=0.90\ \mathrm{s}$; use Eq. `(22-5)` to find total generated audio and phantom share $\rho_{\mathrm{phantom}}$. (2) A user pivot advances epoch to $g=2$, after which a stale primary callback ($r=1$), read-only fork `"Baggage 23 kg"` ($b_{\mathrm{fork}}=1$), and new primary `"Wednesday nonstop"` ($r=2$) arrive; evaluate admission via Eq. `(22-5)`.

<details>
<summary>Hint</summary>

- **Key handle**: By $0.90\ \mathrm{s}$ playback, TTS has already generated $0.90 / 0.15 = 6.0\ \mathrm{s}$; admission uses $(b_{\mathrm{fork}}=1) \lor (r=g_j)$.
- **Common pitfall**: Accidentally dropping valid read-only forks when the primary goal changes.

</details>

<details>
<summary>Key Step</summary>

With $6.00\ \mathrm{s}$ synthesized vs. $0.90\ \mathrm{s}$ heard, phantom share is $\rho_{\mathrm{phantom}} = 1 - 0.15 = 85.00\%$ (the trailing $5.10\ \mathrm{s}$ must be truncated at the played-ms stamp).

</details>

<details>
<summary>Final Answer</summary>

The fence blocks `1` stale primary callback ($r=1$) while admitting both `"Baggage 23 kg"` and `"Wednesday nonstop"`. Fires `L5_DUPLEX_ROLLBACK_TRANSPORT / BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`.

</details>

<a id="e22-10"></a>

#### E22-10: `[T3 Experiment]` ★ Layer 5 · Five-Stage Cascade vs. Native Duplex V2V Tail Attribution

**Problem**: Over $N=4{,}000$ seeded lognormal trials, five stage medians and log-stds are VAD (`380 ms, 0.22`), ASR (`160 ms, 0.25`), LLM (`260 ms, 0.35`), TTS (`140 ms, 0.25`), and Network (`60 ms, 0.30`). Compare cascade vs. native full-duplex $p50/p95/p99$, variance shares via Eq. `(22-6)`, and $p95$ speedup.

<details>
<summary>Hint</summary>

- **Key handle**: Variances add across independent stages, whereas quantiles do not; check Fig. 84(b) for the top variance drivers.
- **Common pitfall**: Reading the 72.8% network slice in full-duplex as worse networking—total variance merely collapsed.

</details>

<details>
<summary>Key Step</summary>

| Voice Architecture | Sum of Stage $p50$ | End-to-End $p50$ | End-to-End $p95$ | End-to-End $p99$ |
|---|---|---|---|---|
| Five-Stage Cascade | $1{,}001.8\ \mathrm{ms}$ | $1{,}025.7\ \mathrm{ms}$ | $1{,}297.0\ \mathrm{ms}$ | $1{,}445.3\ \mathrm{ms}$ |
| Native Full-Duplex S2S | — | $322.8\ \mathrm{ms}$ | $363.3\ \mathrm{ms}$ | $383.3\ \mathrm{ms}$ |

</details>

<details>
<summary>Final Answer</summary>

Cascade variance shares are LLM `46.9%` (`46.88%`), VAD `35.6%` (`35.63%`), ASR `8.3%` (`8.35%`), TTS `6.3%` (`6.27%`), and Network `1.9%` (`1.85%`; sum `98.98%` due to finite-sample covariance), with the top two exceeding `82.5%`. Full-duplex compresses $p95$ by $3.57\times$ safely below `400 ms`, flagging `L5_DUPLEX_ROLLBACK_TRANSPORT / V2V_TAIL_LATENCY_AMPLIFICATION`.

</details>

<a id="e22-11"></a>

#### E22-11: `[T4 System]` ★ Layer 6 · H100 Concurrency Ceiling & 3-Subsystem Heterogeneous Precision

**Problem**: (1) One H100 ($B_{\mathrm{HBM}}=3.35\ \mathrm{TB/s}$, `75%` util) serves `8,192`-token calls at $f_r=12.5\ \mathrm{Hz}$; compare concurrency $C_{\max}$ for 7B FP16 (weights `14 GB`, KV `1.0 GiB`) vs. 30B-A3B MoE FP8 (active `3.3 GB`, KV `0.5 GiB`). (2) With Hessian sensitivities $\mathbf{h}=[1,20,2000]$ and distortion proxy $\sum h_l 4^{-b_l}$, compare uniform 4-bit vs. heterogeneous `[4,8,16]`.

<details>
<summary>Hint</summary>

- **Key handle**: One `80 ms` step provides `201.0 GB` effective bandwidth; convert `GiB` KV to decimal `GB` for matched units.
- **Common pitfall**: Forgetting that large batches activate all `30 GB` of MoE experts under uniform routing.

</details>

<details>
<summary>Key Step</summary>

7B FP16 gives $C_{\max}=\lfloor (201.0-14.0)/1.07374 \rfloor = 174$ streams; 3.3B-active MoE FP8 gives $C_{\max}=\lfloor (201.0-3.3)/0.53687 \rfloor = 368$ streams (falling to `~318` when large batches activate all experts).

</details>

<details>
<summary>Final Answer</summary>

$\mathcal{D}_{\mathrm{unif}} = 2021/256 \approx 7.894531$ vs. $\mathcal{D}_{\mathrm{hetero}} = 1\cdot 4^{-4}+20\cdot 4^{-8}+2000\cdot 4^{-16} \approx 0.004212$, cutting distortion by $1{,}874.3\times$ (guarding against `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF`).

</details>

<a id="e22-12"></a>

#### E22-12: `[T2 Derivation]` ★ Layer 6 · $O(K^2)$ Prefix-Cache Bill Shock & Self-Hosted Break-Even

**Problem**: (1) A $K=20$-turn, `10 min` call adds $\Delta N=750$ input and $N_{\mathrm{out}}=300$ output audio tokens per turn, priced per million tokens at `32 USD` fresh input, `0.40 USD` cached input, and `64 USD` output. Compute per-minute cost on cache hit vs. miss and their ratio via Eq. `(22-7)`. (2) With blended API cost `0.045 USD/min`, self-hosted marginal cost `0.005 USD/min`, and monthly fixed spend `18,000 USD`, find break-even $M^*$ via Eq. `(22-8)`.

<details>
<summary>Hint</summary>

- **Key handle**: Twenty turns replay $20\times 21/2 = 210$ input chunks (20 fresh + 190 cached history chunks); divide total USD by `10 min`.
- **Common pitfall**: Injecting a live timestamp into the system prompt adds 5 tokens yet invalidates all 190 cached history chunks.

</details>

<details>
<summary>Key Step</summary>

Cache hit costs `0.0921 USD/min`; cache miss jumps to `0.5424 USD/min` (`5.89×`, firing `QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK`).

</details>

<details>
<summary>Final Answer</summary>

Eq. `(22-8)` yields $M^* = 18{,}000 / (0.045 - 0.005) = 450{,}000.0\ \mathrm{min/month}$. In addition, `verify_appendix_b.py` validates 12 standard six-layer fault snapshots here, achieving `12/12` (`100%`) layer accuracy and `12/12` (`100%`) joint layer-and-code accuracy.

</details>

Summary of all 12 quantitative diagnostic anchors (aligned with the current 26-document numbering):

| ID | Layer | Chapter Span | Key Quantitative Verification Anchor | Fault Code |
|---|---|---|---|---|
| `E22-01` | Layer 1 | Ch 10, Ch 18 | Residual echo `0.0040` vs. `0.5012` (exceeds VAD trigger) | `AEC_REFERENCE_BYPASS` |
| `E22-02` | Layer 1 | Ch 4, 7, 10 | Fricative retention: WebRTC `100%` / mSBC `99.94%` / HFP `0%` | `HFP_OR_PSTN_NARROWBAND` |
| `E22-03` | Layer 2 | Ch 3 §3.3.4 | 4-tone $f_0$ error: `357.96` vs. `21.31 cents` (`16.8×`) | `CODEC_TONAL_F0_COLLAPSE` |
| `E22-04` | Layer 2 | Ch 3, Ch 14 | Seam step `1.70` → OLA `0.047` (`36.19×` cut) | `VOCODER_CHUNK_BOUNDARY_CLICK` |
| `E22-05` | Layer 3 | Ch 6, Ch 19 | TMRoPE floor 5 s skew `180 ms` vs. rounded `20 ms` | `TMROPE_MULTICLOCK_DRIFT` |
| `E22-06` | Layer 3 | Ch 6, Ch 14 | 15-min KV `5.49` vs. `1.37 GiB`; RoPE shift exact | `KV_PRESSURE_OR_ROPE_SHIFT_BUG` |
| `E22-07` | Layer 4 | Ch 7, Ch 13 | GRPO $p=0.95$ collapse `66.34%`; long CoT audio attn `10%` | `GRPO_ZERO_VARIANCE_COLLAPSE` |
| `E22-08` | Layer 4 | Ch 5, 13, 15 | WER drops `14.86 pp` while MOS collapses `-0.88` (Red Line 2) | `REWARD_HACKING_PROSODY_COLLAPSE` |
| `E22-09` | Layer 5 | Ch 9, Ch 10 | Phantom share `85.0%`; fence drops `1` stale callback | `BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE` |
| `E22-10` | Layer 5 | Ch 9, Ch 10 | Cascade `p95=1297 ms` (LLM `46.9%` + VAD `35.6%`) vs. Duplex `363 ms` | `V2V_TAIL_LATENCY_AMPLIFICATION` |
| `E22-11` | Layer 6 | Ch 3, Ch 14 | H100 streams `174` → `368`; heterogeneous cut `1874.3×` | `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF` |
| `E22-12` | Layer 6 | Ch 10, Ch 14 | Cache miss spikes bill `5.89×`; break-even `450k min/mo` | `QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK` |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en&embed=1" data-sim-title="Lab 6 Micro-Simulator: Three-Subsystem Heterogeneous Quantization & VRAM Concurrency">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 6 H100 Concurrency Ceiling & Heterogeneous Quantization
      <span class="sim-embed-sub">Paired with Triage Card C07 and Capstone Track 2: compare 7B FP16 vs. MoE FP8 concurrency and vocoder tail-precision guards</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-22-4-3"></a>

### 22.4.3 Layer-1 End-to-End Capstone Blueprint & Four-Red-Lines Grading Rubric (Linked to `HB-07`)

This subsection specifies hardware tiers, dual-track Layer-1 specifications, a 30-minute cold-start checklist, and our unified **Four-Red-Lines Pass/Fail Rubric**. Full GPU commands live in **[HB-07 End-to-End Capstones](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**:

| Hardware Tier | Applicable Track | Compute & Budget Requirements | Estimated Effort (M1→M4) |
|---|---|---|---|
| **Tier 0 · Zero-GPU Dry Run** | Track 1 dry run + all M1 baselines | Any CPU laptop, `0 USD` | 2–4 hours |
| **Tier 1 · Cloud API Full Loop** | Full Track 1 WebRTC Voice Agent | CPU laptop + `~5 USD` Realtime API credit | 1–2 days |
| **Tier 2 · Single-GPU Fine-Tuning** | Track 2 LoRA SFT + quantized serving | Single RTX 4090 (`24 GiB`) or A100 (`80 GiB`) | 2–4 days |

> **First-30-Minute Cold-Start Checklist**:
>
> 1. Run `.venv/bin/python scripts/omni_lab.py run appendix_b --lang en` (or `run C08 --trace --lang en`) to confirm all 12 fault snapshots pass;
> 2. Open **[HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** and complete Workshop 1's Tier 0 zero-cost dry run (`GenerationFence` & `PhantomRollbackController`);
> 3. Pick your hardware path: configure mic + API key for Track 1 WebRTC calling, or run Track 2's 10-sample overfit check on a 24 GiB GPU.

#### Capstone Track 1: Sub-400 ms WebRTC Full-Duplex Voice Agent (`HB-07 Workshop 1`)

Capture PCM in browser `AudioWorklet` and route downlink through `MediaStreamAudioDestinationNode` into DOM `<audio>` to engage AEC3. Connect via WebRTC SFU to `Pipecat` or `LiveKit` running `Silero VAD v5` alongside 7.6 MiB ONNX `Smart-Turn v3`. Offload slow tools to async **Remote MCP** (350 ms filler + 3.0 s heartbeat + `Gander` `GenerationFence`), and on barge-in send client played-ms `conversation.item.truncate` while flushing playback queues.

| Segment & Evidence Item | Baseline Components & Anti-Failure Guards | Hard Pass Gate | Probe & Chapters |
|---|---|---|---|
| **Edge Stereo V2V Latency** | WebRTC Opus + static prefix cache + streaming first chunk | $p50 \le 320\ \mathrm{ms}$, **$p95 \le 400\ \mathrm{ms}$**, $p99 \le 550\ \mathrm{ms}$ | Edge stereo waveform timestamps (Ch 10) |
| **Barge-In & Backchannels** | 5-state FSM + `Smart-Turn v3` + consecutive frame gate | Stop playback **$\le 250\ \mathrm{ms}$**; BC false cut **$< 5\%$** | Inject 10 "uh-huh/yeah" & 10 barge-ins (Ch 9) |
| **Echo & Phantom Context** | DOM `<audio>` AEC3 + played-ms truncation | Single-talk **$\mathrm{ERLE} \ge 20\ \mathrm{dB}$**; phantom leaks **$= 0$** | Cross-corr ERLE + history diff (`E22-01/09`) |
| **Async MCP & Cache Economics** | `TaskLedger` fence $g_j$ + frozen static prefix | Stale leaks over 5 pivots **$= 0$**; cache hit **$\ge 80\%$** | Delayed callbacks + `cached_tokens` (`E22-12`) |

#### Capstone Track 2: Bilingual Curation → `ms-swift` Omni LoRA SFT → Red-Lines Audit → Heterogeneous Serving (`HB-07 Workshop 2`)

1. **Data Curation & Compliance Gate (Ch 11)**: Assemble 500 bilingual ZH–EN dialogues; run SNR/DNSMOS filtering, acoustic shingle MinHash dedup (drop Jaccard $\ge 0.80$), and the four-layer license gate rejecting `NC` and `GPL-3.0` contamination.
2. **`ms-swift` Omni LoRA SFT (Ch 12–13)**: Fine-tune Apache-2.0 `Qwen2.5-Omni-7B` (LoRA $r=16$, BF16) or `Qwen3-ASR-1.7B` with **$\rho_{\mathrm{txt}}\approx 0.50$** pure-text replay; set `ENABLE_AUDIO_OUTPUT=0` under DeepSpeed ZeRO-3 to avoid Talker stalls.
3. **Four Red Lines & Tonal Audit (Ch 15, Ch 3 §3.3.4, Ch 4 §4.2.5)**: Evaluate bilingual MER, text-regression cap, 4-tone $f_0$ RMSE, paired CMOS blind listening, and raw-reference `SIM-o` on held-out sets.
4. **Heterogeneous Quantization & Dual Serving (Ch 14)**: Serve in cloud via `vLLM-Omni / SGLang-Omni` (FP8 + decoupled Thinker–Talker) and on edge via `llama.cpp-omni / sherpa-onnx`, locking the final two vocoder layers to FP16/FP32 and verifying $\mathrm{RTF}_{\mathrm{hop}}$ and SER over a 10-min continuous stream.

> **Optional Specialization (Codec & Watermark Audit Bench)**: Swap Track 2's SFT for a cross-codec audit across at least 3 open codecs (Mimi, Qwen-TTS-12Hz, FSQ family) evaluating tonal $f_0$, FOA spatial fidelity, and re-encoding watermark survival (Chapters 3, 15, 16, 18 & `HB-01`/`HB-06`) under the same rubric below.

#### Unified Four-Red-Lines Pass/Fail Capstone Grading Rubric

| Evaluation Pillar (Red Line) | Mandatory Quantitative Metrics | Pass Threshold | Hard Fail Rejection | Minimal Probe |
|---|---|---|---|---|
| **Red Line 1 · Blind Test & Tones** | Paired CMOS 95% CI lower bound; 4-tone $f_0$ RMSE | CMOS LB **$\ge -0.10$**; $f_0$ **$< 50\ \mathrm{cents}$** | UTMOS-only or cross-panel MOS; $f_0 > 100\ \mathrm{cents}$ | Loudness-matched blind test + tone probe (`E22-03`) |
| **Red Line 2 · ASR & Cloning** | Bilingual MER; text regression; `SIM-o` | MER improves; text drop **$\le 1.5\ \mathrm{pp}$**; **$\mathrm{SIM\text{-}o} \ge 0.70$** | Mixed `SIM-r` or unpinned text normalizer | Single normalizer + raw embeddings (`E21-15`) |
| **Red Line 3 · Streaming Latency** | Hop $\mathrm{RTF}_{\mathrm{hop}}$; edge $p95\ L_{\mathrm{V2V}}$ | **$\mathrm{RTF}_{\mathrm{hop}} < 0.70$**; Agent **$p95 \le 400\ \mathrm{ms}$** | Window-divided RTF; mean-only hiding $p95/p99$ | 10-min stream stress + stereo capture (`E21-08/E22-10`) |
| **Red Line 4 · Quant & Prosody** | Quantized SER drift; 4–7 kHz fricatives & clicks | SER drop **$\le 1.5\ \mathrm{pp}$**; zero periodic clicks | Clean WER/chrF only, or full-INT4 vocoder | Emotion probe + fricative spectrum & seam diff (`E22-04/11`) |
| **Compliance (`L01–L29`)** | 5-tier license SBOM; intrinsic watermark detection | **0 `NC`/`GPL-3.0`** contamination; watermark survives re-encode | Unaudited NC/GPL weights/data or missing watermark hook | `SOURCES.lock.json` & `HB-06` + re-encode test |

**Four-Milestone Delivery Ladder**:

- **M1 (Zero-GPU Baseline)**: passes single-chapter kernels plus `omni_lab.py run appendix_b --lang en` with an architecture budget.
- **M2 (Single-Stream Prototype)**: launches live inference or LoRA SFT per `HB-07`.
- **M3 (Counterexample Stress)**: injects at least 3 failure regimes (noise + backchannels, 8 kHz Bluetooth, 10-min KV eviction, or uniform 4-bit) to quantify defense gains.
- **M4 (Launch Review)**: signs off every row of the rubric, license SBOM, and break-even model (Eq. `(22-7)`–`(22-8)`).

```bash
.venv/bin/python scripts/omni_lab.py run appendix_b --lang en
.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --exercise E22-09 --trace --lang en
.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --triage-card C01 --trace --lang en
```
