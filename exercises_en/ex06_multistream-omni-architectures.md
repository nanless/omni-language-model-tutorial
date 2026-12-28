# Workbook: Chapter 6: Multi-Stream Autoregressive & Unified Omni Architectures

🌐 [简体中文](../exercises/ex06_multistream-omni-architectures.md) ｜ **English**

> This companion workbook collects all **18** zero-GPU exercises and progressive solutions (`E06-01–E06-18`) for [Chapter 6: Multi-Stream Autoregressive & Unified Omni Architectures](../chapters_en/06_multistream-omni-architectures.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 6: Multi-Stream Autoregressive & Unified Omni Architectures](../chapters_en/06_multistream-omni-architectures.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch06`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch06 --list`

---

### 6.6.2 Zero-GPU Exercises (5 Core Inline + 13 Extended in Drawer)

All 18 deterministic pure-NumPy implementations live in [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py) (kernels: `delay_pattern.py`, `rope_tmrope.py`, `attention_kv_cache.py`):

```bash
.venv/bin/python -m codes.chapters.ch04.chapter04_experiments
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --check
```

Below are the **5 core exercises** (`E06-01`, `E06-08`, `E06-11`, `E06-14`, `E06-16`), with the remaining 13 extended exercises inside the collapsible drawer.

<a id="e06-01"></a>

#### E06-01: Step Count, Attention Cost & First-Frame Delay Across Four Multi-Stream Patterns

**Problem** `[Hand Calc + Verify]`: Given $D = 8\ \mathrm{s}$, $f_r = 12.5\ \mathrm{Hz}$ ($T_a = 100$ frames), and $Q = 8$ codebooks, use Eqs. (6-3), (6-5), and (6-10) to compute for Flatten, Parallel, MusicGen linear delay ($\Delta_q = q-1$), and RQ-Transformer ($\Delta_{\mathrm{ac}} = 1$): (1) global steps $S$; (2) causal attention pairs and linear-delay share; (3) complete first-frame latency.

<details>
<summary>Hint</summary>

Each frame is `80 ms`; causal pairs including diagonal equal $S(S+1)/2$; linear delay waits $(1+\Delta_Q)=8$ frames, not $7$.

</details>

<details>
<summary>Key Step</summary>

Flatten takes $800$ steps; Parallel and RQ Temporal take $100$ steps; linear delay takes $107$ steps.

</details>

<details>
<summary>Final Answer</summary>

Causal attention pairs: Flatten `320,400`, linear delay `5,778` (ratio `0.018034`, `~1.80%`). First-frame latency: Flatten & Parallel `80.0 ms`, linear delay `640.0 ms`, RQ-Transformer `160.0 ms` (matches CLI `worked_example`).

</details>

<a id="e06-08"></a>

#### E06-08: Unified-Vocabulary Softmax Competition & Cross-Modal Gradient Leakage

**Problem** `[Hand Calc + Verify]`: Given text logits `[2.5, 1.0, 0.2, -0.5]` (target index 0) and audio logits `[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]`, use Eq. (6-16) to compare separate vs. unified heads on text loss and audio probability leakage under (1) zero drift and (2) `+2.0` uniform upward audio logit drift.

<details>
<summary>Hint</summary>

Shifting audio logits by `+2.0` multiplies $Z_A$ by $e^2 \approx 7.3891$; extra loss equals $-\ln(1 - P_{\mathrm{leak}}^{\mathrm{aud}})$.

</details>

<details>
<summary>Key Step</summary>

$Z_T \approx 16.728709$; separate-head loss remains fixed at `0.317126 nats` (`0.0` drift change).

</details>

<details>
<summary>Final Answer</summary>

Without drift, audio leaks `36.62%` (`0.366236`) and unified loss is `0.773205 nats`; after `+2.0` drift, leakage jumps to `81.02%` (`0.810245`) and text loss surges to `1.979147 nats` (`6.24×` separate head; matches CLI `worked_example`).

</details>

<a id="e06-11"></a>

#### E06-11: 40 ms Wall-Clock Alignment for 2-Second Interleaved AV Chunks

**Problem** `[Hand Calc + Verify]`: A `4.0 s` AV clip has `25 Hz` audio and `2 fps`, $16\times 16$ video interleaved in `2.0 s` chunks (video before audio) on a `40.0 ms` TMRoPE clock. Using Eq. (6-21), find (1) chunk count and audio/video token counts; (2) TMRoPE tick and 1D index gap at $t_{\mathrm{c}}=1.0\ \mathrm{s}$; (3) peak 1D gap and max TMRoPE offset.

<details>
<summary>Hint</summary>

Each `2 s` chunk holds `1,024` video tokens plus `50` audio tokens; at $t_{\mathrm{c}}=1.0\ \mathrm{s}$, video starts at `#512` and audio sits at `1024+25`.

</details>

<details>
<summary>Key Step</summary>

Total `2` chunks, `100` audio tokens, and `2,048` video tokens.

</details>

<details>
<summary>Final Answer</summary>

At $t_{\mathrm{c}}=1.0\ \mathrm{s}$, tick $p_t=25$ and 1D gap is `537` tokens; peak chunk-start 1D gap is `1,024` tokens, while max TMRoPE time offset is strictly `0`.

</details>

<a id="e06-14"></a>

#### E06-14: ★ Compute-Active vs. Lookup-Memory Params: Qwen3-Omni MoE & Qwen3.8-Omni-Flash 51.2B Engram Ledger

**Problem** `[Hand Calc + Verify]`: Using Eq. (6-26) and §6.4.1–§6.4.2, complete three audits. (1) Compute total params, active compute params, and FFN speedup for Qwen3-Omni Thinker (48L, $d=2048, E=128$, Top-8, SwiGLU $d_{\mathrm{ff}}=768, H_q=32, H_{\mathrm{kv}}=4, d_h=128$, untied $V=151{,}936$). (2) Compare trunk active ratios across five flagship MoEs. (3) Break down **Qwen3.8-Omni-Flash** (`125B` trunk / `~6.0B` active + **`51.2B` external Engram lookup params**) into BF16 static VRAM (`GiB`) and active-to-total-stored ratio.

<details>
<summary>Hint</summary>

SwiGLU uses $3 d d_{\mathrm{ff}}$ per expert; untied embeddings take $2Vd$; $1\ \mathrm{GiB}=2^{30}\ \mathrm{B}$, BF16 = `2 B/param`; Engram does $O(1)$ lookup without dense matmuls.

</details>

<details>
<summary>Key Step</summary>

Qwen3-Omni single expert is `4.719 M`, total **`30.53 B`**, active **`3.35 B`**, FFN speedup $E/k = \mathbf{16.0\times}$.

</details>

<details>
<summary>Final Answer</summary>

- **Five flagship trunk active ratios (CLI-compatible)**: Qwen3-Omni Thinker `10.82%` (formula exact `10.97%`), Talker `10.00%`, Ming-Flash-Omni-2.0 `6.10%`, **Qwen3.8-Omni-Flash `4.80%`** (`6.0/125.0`), LongCat-Flash-Omni `4.82%`.
- **Qwen3.8-Omni-Flash 51.2B Engram ledger**: total stored params `176.2 B`; BF16 VRAM splits into `232.83 GiB` (trunk) + `95.37 GiB` (Engram) = `328.20 GiB`; per-step matmuls touch only `~6.0 B` (**`3.41%`** of stored params), expanding static knowledge at $O(1)$ lookup cost.

</details>

<a id="e06-16"></a>

#### E06-16: ★ Gated DeltaNet Single-Step Overwrite Identity & 256k Hybrid VRAM Reduction

**Problem** `[Hand Calc + Code Check]`: Using Eqs. (6-28)–(6-30): (1) verify equivalence error of both update forms at $\alpha_t=0.9, \beta_t=0.7$; (2) write $\mathbf{v}_{\mathrm{old}}=[2,-1,3,0.5]^\top$ then overwrite $\mathbf{v}_{\mathrm{new}}=[-0.5,4,1,-2]^\top$ at unit key $\mathbf{k}=[0.6,0.8,0,0]^\top$ ($\alpha_t=\beta_t=1$), comparing additive vs. DeltaNet readback error; (3) compute 256k VRAM savings of 3:1 hybrid (12 BF16 GQA layers $H_{\mathrm{kv}}=4, d_h=128$ + 36 FP32 linear layers $H_{\mathrm{lin}}=16, d_k=d_v=128$) vs. 48-layer full GQA.

<details>
<summary>Hint</summary>

Additive linear attention leaves exact residual $\|\mathbf{v}_{\mathrm{old}}\|_2$; 36 FP32 linear layers take `36.00 MiB ≈ 0.0352 GiB`.

</details>

<details>
<summary>Key Step</summary>

Unrolled identity holds to machine precision; 48-layer full GQA at 256k consumes `24.0000 GiB`.

</details>

<details>
<summary>Final Answer</summary>

Additive readback error is `3.774917`, whereas Gated DeltaNet matches exact readback to machine precision; 3:1 hybrid uses **`6.0352 GiB`**, saving **`74.85%`**.

</details>

<details>
<summary>Extended Exercises: Remaining 13 Zero-GPU Labs (E06-02 to E06-07, E06-09 to E06-10, E06-12 to E06-13, E06-15, E06-17 to E06-18)</summary>

<a id="e06-02"></a>

#### E06-02: Generalized Delay Offset $\Delta_q$ Causality & Moshi Acoustic Delay

**Problem** `[Hand Calc + Verify]`: At $Q = 8, f_r = 12.5\ \mathrm{Hz}$: (1) count intra-frame causal pairs satisfied under Eq. (6-6) by MusicGen $\Delta_q=q-1$ vs. Moshi $\boldsymbol{\Delta}=(0,\Delta_{\mathrm{ac}},\dots,\Delta_{\mathrm{ac}})$; (2) compute first-frame delay for MusicGen and Moshi ($\Delta_{\mathrm{ac}}=1, 2$); (3) give grid shape and 0-based step `s=3` (1-based `s=4`) frame indices for $T_a=4, Q=4$ linear delay.

<details>
<summary>Hint</summary>

$Q=8$ has $\binom{8}{2}=28$ ordered pairs; apply $t=s-\Delta_q$ at 0-based `s=3`.

</details>

<details>
<summary>Key Step</summary>

MusicGen covers all 28 pairs; Moshi temporal steps cover 7 semantic-to-acoustic pairs while Depth covers the other 21.

</details>

<details>
<summary>Final Answer</summary>

First-frame delay: MusicGen `640.0 ms`, Moshi $\Delta_{\mathrm{ac}}=1$ `160.0 ms`, $\Delta_{\mathrm{ac}}=2$ `240.0 ms`; grid shape `7×4`, 0-based `s=3` frames `(3, 2, 1, 0)` (1-based `(4, 3, 2, 1)`).

</details>

<a id="e06-03"></a>

#### E06-03: Irreducible Mutual-Information Lower Bound of Parallel Independence

**Problem** `[Hand Calc + Verify]`: For $P(0,0)=P(1,1)=0.45,\ P(0,1)=P(1,0)=0.05$, compute via Eq. (6-4): (1) joint entropy and exact coupled PPL; (2) optimal parallel cross-entropy and PPL; (3) irreducible KL floor (bits) and PPL inflation factor.

<details>
<summary>Hint</summary>

Both marginals are `(0.5, 0.5)`; divide nats by $\ln 2 \approx 0.693147$ for bits.

</details>

<details>
<summary>Key Step</summary>

Joint entropy `1.018230 nats` (`PPL=2.7683`); parallel minimum `1.386294 nats` (`PPL=4.0000`).

</details>

<details>
<summary>Final Answer</summary>

Irreducible KL equals mutual information `0.368064 nats` (`0.531004 bits`), inflating PPL by `1.4449×`.

</details>

<a id="e06-04"></a>

#### E06-04: RQ-Transformer Chain-Rule Verification & Independent Depth Weight Inflation

**Problem** `[Zero-GPU Lab]`: (1) Run the toy Temporal–Depth stack ($d_{\mathrm{temp}}=8, d_{\mathrm{dep}}=4, V_{\mathrm{txt}}=6, V_{\mathrm{aud}}=4, Q=4$, target `(1,0,3,2)`) to verify Eq. (6-9) chain-rule error; (2) estimate parameters for 6-layer $d=1024$ (`12 d^2`/layer) Depth Transformer shared vs. 8 independent sets.

<details>
<summary>Hint</summary>

Separate per-step weights multiply both parameter count and per-frame weight reads by $8\times$.

</details>

<details>
<summary>Key Step</summary>

Joint frame log-prob `-6.825390` with `0.0` chain-rule error.

</details>

<details>
<summary>Final Answer</summary>

Single 6-layer set is `75.50 M` params; 8 independent sets swell to `603.98 M`.

</details>

<a id="e06-05"></a>

#### E06-05: MiMo-Audio $P=4$ Patch Compression & Quadratic Attention Speedup

**Problem** `[Hand Calc + Verify]`: Feed `8.0 s`, `25 Hz`, $Q=8$ audio into a $P=4$ patch encoder (proj dim `24`, Eq. 6-32). Find (1) input rate, patch rate, and patch duration; (2) patch count, codes/patch, and output shape; (3) quadratic attention speedup vs. frame-level and Flatten.

<details>
<summary>Hint</summary>

Total frames = `200`; quadratic speedups are $P^2$ and $(PQ)^2$.

</details>

<details>
<summary>Key Step</summary>

Input `200 tok/s` compresses to `6.25 Hz` (`160.0 ms`/patch).

</details>

<details>
<summary>Final Answer</summary>

`50` patches, `32` codes/patch, shape `50×24`; quadratic speedup `16.0×` vs. frame-level and `1,024.0×` vs. Flatten.

</details>

<a id="e06-06"></a>

#### E06-06: GLM-4-Voice `13:26` Interleaving & 175 bps Startup Buffer

**Problem** `[Hand Calc + Verify]`: For `12.5 Hz`, $V_a=16{,}384$ single codebook with `13:26` interleaving (26 text + 52 audio), use Eqs. (6-12)–(6-13) to compute (1) bits/token and bitrate; (2) total steps; (3) global step of the 10th audio token and startup audio buffer.

<details>
<summary>Hint</summary>

$16{,}384=2^{14}$; block 1 emits 13 text tokens before audio begins.

</details>

<details>
<summary>Key Step</summary>

`14 bits`/token, `175.0 bps`, total length `78` steps.

</details>

<details>
<summary>Final Answer</summary>

The 10th audio token lands at step `23`, buffering `800.0 ms` (far below the `2,080.0 ms` full chunk).

</details>

<a id="e06-07"></a>

#### E06-07: Step-Audio `2:3` Dual-Codebook Harmonic Alignment & Total Bitrate

**Problem** `[Hand Calc + Verify]`: Under Eq. (6-14), compute for linguistic (`50/3 Hz`, $V=1{,}024$) and semantic (`25 Hz`, $V=4{,}096$) streams: (1) block periods and drift; (2) nominal `16.7 Hz` combined token rate; (3) exact and nominal total bitrate.

<details>
<summary>Hint</summary>

$1{,}024=2^{10}$ and $4{,}096=2^{12}$.

</details>

<details>
<summary>Key Step</summary>

Both streams share an exact `120.0 ms` block period (`0.0 ms` drift).

</details>

<details>
<summary>Final Answer</summary>

Combined rate `41.7 tok/s`; exact bitrate `466.67 bps`, nominal `467.0 bps`.

</details>

<a id="e06-09"></a>

#### E06-09: Thinker–Talker Continuous Bridge vs. Hard Text Bottleneck

**Problem** `[Hand Calc + Verify]`: Shared $\mathbf{e}_{\mathrm{txt}}=[1.0, 0.5, -0.5, 0.2]^\top$ with Thinker states $[0.8, 0.6, 0.4, 0.2]^\top$ and $[-0.8, -0.6, 0.4, 0.2]^\top$. Under linear Eq. (6-18), compute raw distance and bridged distance at $\alpha=0,\ 0.5$.

<details>
<summary>Hint</summary>

Identical text embeddings cancel in subtraction, leaving $\alpha\|\mathbf{h}_1-\mathbf{h}_2\|_2$.

</details>

<details>
<summary>Key Step</summary>

Raw Thinker distance equals `2.0`.

</details>

<details>
<summary>Final Answer</summary>

At $\alpha=0$, conditioning collapses to `0.0`; at $\alpha=0.5$, it retains exact distance `1.0`.

</details>

<a id="e06-10"></a>

#### E06-10: 3D TMRoPE `[16, 24, 24]` Orthogonality, 1D Degeneration & 3D Shift Invariance

**Problem** `[Zero-GPU Lab]`: Apply Eqs. (6-20)–(6-22) to $d_h=128$ vectors and verify (1) `(37,37,37)` vs. 1D RoPE(37) error; (2) norm preservation error; (3) dot-product error after shifting `(10,2,3)` and `(25,5,1)` jointly by `(+15,+4,+7)`.

<details>
<summary>Hint</summary>

`[16,24,24]` specifies 64 orthogonal 2D rotations (128 dims).

</details>

<details>
<summary>Key Step</summary>

1D degeneration and norm errors are strictly `0.0`.

</details>

<details>
<summary>Final Answer</summary>

Joint 3D shift preserves double-precision inner product to machine precision.

</details>

<a id="e06-12"></a>

#### E06-12: Dual-System Thinker + Talker + Streaming Encoder KV Ledger

**Problem** `[Hand Calc + Verify]`: Single BF16 stream with Thinker (48L, $H_{\mathrm{kv}}=4, d_h=128, 16\ \mathrm{tok/s}$), Talker (24L, $H_{\mathrm{kv}}=4, d_h=128, 8\ \mathrm{tok/s}$), and AuT (32L, $H_{\mathrm{kv}}=16, d_h=80$, `8 s` window). Compute Eq. (6-23) KV totals at `1 / 10 / 60 min` and 60-min shares.

<details>
<summary>Hint</summary>

Bytes/token $= 2 L H_{\mathrm{kv}} d_h b$; encoder window caps at 100 frames (`15.62 MiB`).

</details>

<details>
<summary>Key Step</summary>

`1 min` totals `128.12 MiB`; `10 min` totals `1,140.62 MiB`.

</details>

<details>
<summary>Final Answer</summary>

`60 min` reaches `6.6071 GiB` (Thinker `79.82%`, Talker `19.95%`, encoder `0.23%`).

</details>

<a id="e06-13"></a>

#### E06-13: ★ Sparse Top-$k$ MoE Router Forward & Load-Balancing Loss Bounds

**Problem** `[Hand Calc + Verify]`: On a toy $E=8, k=1, N=8$ MoE using Eqs. (6-24)–(6-25), verify (1) uniform routing $\mathcal{L}_{\mathrm{aux}}$; (2) single-expert collapse ceiling; (3) local weight-sum conservation error.

<details>
<summary>Hint</summary>

Separate hard dispatch counts $f_e$ from soft mean probabilities $P_e$.

</details>

<details>
<summary>Key Step</summary>

Uniform dispatch gives `1.0`; a 4-expert slight-win counterexample can dip to `0.408`.

</details>

<details>
<summary>Final Answer</summary>

Single-expert collapse approaches `8.0`; weight-sum conservation error is strictly `0.0`.

</details>

<a id="e06-15"></a>

#### E06-15: ★ Strictly Causal Code2Wav Upsampling vs. Sliding DiT Lookahead Wait

**Problem** `[Hand Calc + Verify]`: (1) Following [Chapter 3 §3.5.4](../chapters_en/03_neural-codecs-tokenizers.md#sec-3-5-4), compute Code2Wav's total factor, output sample rate, and first-frame latency for `12.5 Hz` through `[8,5,4,3]` and `[2,2]`; (2) compare receptive field and first-chunk wait for sliding DiT (block 24, 2 lookback, 1 lookahead, `50 Hz`).

<details>
<summary>Hint</summary>

Sliding DiT spans 4 blocks and waits for current + 1 lookahead = 2 blocks before playback.

</details>

<details>
<summary>Key Step</summary>

Code2Wav upsamples `1,920×` to `24,000.0 Hz`, playing after `80.0 ms`.

</details>

<details>
<summary>Final Answer</summary>

Sliding DiT spans 4 blocks and waits `48` tokens (`960.0 ms`) for the first chunk.

</details>

<a id="e06-17"></a>

#### E06-17: ★ ARIA Adaptive Interleaving vs. Fixed `1:2` Robustness

**Problem** `[Hand Calc + Verify]`: On a digit-dense stream (40 text / 50 audio, $R=1.25$) and slow expressive stream (20 text / 85 audio, $R=4.25$), compare Eq. (6-31) ARIA vs. fixed `1:2` on peak overshoot and trailing audio tail.

<details>
<summary>Hint</summary>

ARIA emits audio only while $(N_{\mathrm{sp}}+1)/N_{\mathrm{txt}}\le R_{\mathrm{global}}$.

</details>

<details>
<summary>Key Step</summary>

On the digit stream, ARIA overshoot is `0.0` vs. fixed `1:2`'s `+0.75`.

</details>

<details>
<summary>Final Answer</summary>

On the slow stream, fixed `1:2` piles `47` trailing frames while ARIA leaves only `5`.

</details>

<a id="e06-18"></a>

#### E06-18: ★ Multi-Constraint Omni Architecture Selection Audit

**Problem** `[Hand Calc + System Audit]`: Filter the candidate table below via Eq. (6-33) to find the unique feasible model for each of four deployment profiles:

| Candidate Model | VRAM $V$ (GiB) | TTFA (ms) | Max Audio $H_{\mathrm{aud}}$ (h) | Commercial Open | Voice Out |
|---|---:|---:|---:|:---:|:---:|
| **MiniCPM-o-4.5** | $10.5$ | $320$ | $0.50$ | Yes | Yes |
| **Qwen3-Omni-30B-A3B** | $64.0$ | $234$ | $0.67$ | Yes | Yes |
| **Qwen3.5-Omni-Flash-API** | $0.0$ (cloud) | $235$ | $10.00$ | No (closed) | Yes |
| **Gemma-4-E4B** | $6.5$ | $200$ | $0.0083$ | Yes | No |
| **Qwen2.5-Omni-3B** | $7.5$ | $650$ | $0.50$ | No (research) | Yes |

Profiles: (1) edge laptop ($\le 12\ \mathrm{GiB},\ \le 500\ \mathrm{ms},\ \ge 0.1\ \mathrm{h}$, open commercial + voice); (2) single-GPU private ($\le 80\ \mathrm{GiB},\ \le 250\ \mathrm{ms},\ \ge 0.5\ \mathrm{h}$, open commercial + voice); (3) 10-hour analysis (API allowed, $\le 1000\ \mathrm{ms},\ \ge 10\ \mathrm{h}$, voice); (4) edge short-clip ASR ($\le 8\ \mathrm{GiB},\ \le 400\ \mathrm{ms},\ \ge 0.005\ \mathrm{h}$, open commercial + text only).

<details>
<summary>Hint</summary>

Filter sequentially by license, modality, VRAM, latency, and duration; `Qwen2.5-Omni-3B` fails both latency and research-only license.

</details>

<details>
<summary>Key Step</summary>

Profile 1 leaves only `MiniCPM-o-4.5`; Profile 2 leaves only `Qwen3-Omni-30B-A3B`.

</details>

<details>
<summary>Final Answer</summary>

Unique feasible models: (1) **MiniCPM-o-4.5**; (2) **Qwen3-Omni-30B-A3B**; (3) **Qwen3.5-Omni-Flash-API**; (4) **Gemma-4-E4B**.

</details>

</details>

---

<a id="cap-06"></a>

## System Design Capstone (CAP-06): Interleaved Backbone vs. Thinker–Talker Selection, Latency & Single-GPU VRAM Design

> **Back to Core Theory**: Review [Chapter 6 §6.1 Multi-Stream Factorization](../chapters_en/06_multistream-omni-architectures.md#sec-6-1) and [§6.3–§6.4 Thinker–Talker, TMRoPE & Sparse MoE](../chapters_en/06_multistream-omni-architectures.md#sec-6-3) before completing the architecture trade-offs and sizing budget.

> **Scope Note**: This is a standalone open-ended system-design capstone (separate from numbered exercises `E06-01–E06-18`). It synthesizes native early fusion versus dual-brain decoupling, multi-codebook scheduling, 3D TMRoPE wall-clock sync, sparse MoE VRAM math, and `3:1` Gated DeltaNet long-context serving from Chapter 6.

### Scenario & Hard Constraints

An ed-tech and smart-hardware team must ship two live audiovisual interaction product lines targeting `TTFA <= 260 ms` with continuous `2 fps` video plus speech:

- **Product Line 1 (On-Premises Cloud `1×A800-80GB`, `sm_80`)**: Requires commercially permissive open weights, `8` concurrent `30-minute` continuous audiovisual tutoring sessions per card, and strong math/coding reasoning with minimal voice tax.
- **Product Line 2 (Offline Edge Device, `16 GiB` RAM)**: Requires zero-network local execution, commercially permissive open weights, and live audiovisual understanding with streaming voice output.

### Deliverables

1. **Architecture Verdict & Dual-Line Blueprints**:
   - Argue across all four §6.0 axes (gradient impedance mismatch, sample efficiency and voice tax, shallow cross-modal ceiling, modular heterogeneous quantization) why adapter bridging or Thinker–Talker decoupling fits these two lines—and when early fusion or split heads win instead. Evaluate `Qwen3-Omni-30B-A3B`, `ZONOS3-Small` (`61B/3.9B`), and `MiniCPM-o 4.5` (`9B`) via Eq. (6-33) using [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license) and [`HB-02 §5`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-5).
   - Diagram the `1×A800-80GB` cloud stack, justify `80 ms` interleaved 3D TMRoPE over `40 ms` contiguous slicing, specify heterogeneous quantization boundaries, and compute the `8`-stream `30-minute` VRAM and bandwidth budget.
2. **Two Production Incident Postmortems (Root Cause & Quantitative Fix)**:
   - **Incident A (A800 Single-GPU OOM & `sm_80` Quantization Mismatch)**: Seeing `ZONOS3-Small`'s `3.9B` active parameters, engineers load BF16 weights onto one `A800-80GB` and hit immediate OOM, then force `FP8` weights and trigger kernel errors or slowdowns. Adding `2 fps` video under dual full GQA exhausts VRAM again at minute `20`. Provide exact VRAM math and `sm_80`-native fixes.
   - **Incident B (Post-Barge-In Amnesia + Multi-Codebook Ghosting)**: The Thinker runs 4 words ahead of the Talker; after a user interrupts at `240 ms`, the assistant continues as if all 5 words were spoken. On a parallel $Q=8,\ 12.5\ \mathrm{Hz}$ prototype using linear delay $\Delta_q = q - 1$, first-frame delay hits `640 ms` and an off-by-one shift adds metallic high-frequency ghosting. Provide structured fixes for both.

<details><summary>100-Point System Design Rubric & Reference Architecture</summary>

```text
[Cloud 1x A800-80GB (sm_80) Dual-Brain Stack]
  Mic (16 kHz)  -> [AuT 12.5 Hz (BF16)] --+
  Cam (2 fps)   -> [ViT Frontend (BF16)] -+-> [80 ms Interleaved 3D TMRoPE]
                                                       |
                                                       v
                                      [Thinker (W4A16/W8A16 Marlin)]
                                                       | (detach() + text/feature bypass)
                                                       v
                       [Talker (BF16) + 5L MTP + Code2Wav (234 ms)]
                                                       |
                                                       v
                       [Playback-Clock Cutoff Write-Back]

[Offline Edge 16 GiB Stack]
  MiniCPM-o 4.5 (Apache-2.0, 9B: 4-bit weights ~6.5 GiB + dual-brain KV ~4-5 GiB <= 12 GiB runtime)
```

| Grading Dimension | Points | Full-Credit Criteria |
|---|---:|---|
| **1. Early Fusion vs. Dual-Brain Rationale & Line Selection** | `25` | Covers all four §6.0 axes, showing how `detach()` protects coding/math from the voice tax while unlocking heterogeneous quantization; selects `Qwen3-Omni-30B-A3B` or Marlin-quantized `ZONOS3-Small` for cloud and `MiniCPM-o 4.5` for edge via Eq. (6-33), rejecting research-only models and audio-less Llama 4 / Gemma 4 `26B`. |
| **2. TMRoPE Wall-Clock & Multi-Stream Latency Budget** | `20` | Proves `80 ms` round-robin TMRoPE (`[24,20,20]`) extends temporal reach from `2.18 s` (`40 ms` contiguous) to `> 47 min` locked 1:1 with `12.5 Hz` AuT; contrasts `5L MTP + Code2Wav` (`234 ms`) against sliding-window DiT (`~1,040 ms`). |
| **3. Incident A Analysis (A800 VRAM Math & Long-Context KV)** | `25` | Computes `ZONOS3-Small` `61B` BF16 raw weight footprint (`~113.6 GiB > 80 GiB`, proving active params never determine VRAM); notes `A800 sm_80` lacks native FP8 and switches to **`W4A16` (`~31 GiB`) or `W8A16` (`~57 GiB`) Marlin** while keeping front-ends/Talker in BF16; applies `3:1` Gated DeltaNet (`75%` KV saving) or context compression to tame `9×` `2 fps` video KV growth. |
| **4. Incident B Analysis (Barge-In Write-Back & Codebook Layout)** | `20` | Traces dual-brain desync to Thinker lookahead buffering and enforces client playback-clock truncation write-back; proves $Q=8$ linear delay hits `(1+7)×80 = 640 ms`, switching to RQ-Transformer (`160 ms`) or 5L MTP and adding unit-tested `s - \Delta_q` index assertions to eliminate `80 ms` ghosting. |
| **5. High-Concurrency & Fallback Governance** | `10` | Accounts for MoE union-of-experts bandwidth saturation $1 - (1 - k/E)^B$ at high concurrency $B$, plus an open self-hosted fallback plan against closed-API outages or data-residency limits. |

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Early Fusion vs. Dual-Brain Decoupling & Voice-Tax Control**: One shared vocabulary pits text against dense audio gradients and degrades coding or math reasoning. Thinker–Talker decoupling uses `detach()` to keep text reasoning tax-free and unlock heterogeneous quantization, provided interrupted speech writes back the client's played prefix.
> 2. **Codebook Scheduling Sets First-Packet Lag & 3D TMRoPE Locks Time**: Linear delay across $Q=8$ codebooks stretches first-frame wait to `640 ms`, whereas RQ-Transformer or `5L` MTP cuts it back to `160–234 ms`. Round-robin `80 ms` TMRoPE locks `1:1` with `12.5 Hz` audio frames and stretches temporal reach past `47` minutes.
> 3. **Total Parameters Set VRAM & Hybrid Recurrence Tames Long Contexts**: MoE memory depends on total parameters rather than active ones, and high concurrency drives expert union bandwidth toward dense reads. A `3:1` Gated DeltaNet cuts video-audio KV cache by `75%`, while quantization must match GPU architecture (`BF16` or Marlin `W4A16/W8A16` on `sm_80`, avoiding native FP8).
>
> **Next Chapter Navigation**: You now hold the complete unified omni backbone across multi-stream scheduling, 3D wall clocks, and long-context memory budgets. Feeding audio into a unified brain is only half the problem; move to **[Chapter 7: General Audio Understanding, Paralinguistic Emotion & Acoustic Reasoning](../chapters_en/07_audio-understanding-reasoning.md)** to confront order-erasing pooling, literal-text sarcasm hijacking, and inverted scaling in ungrounded audio chains of thought.

---
