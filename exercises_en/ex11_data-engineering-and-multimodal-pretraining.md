# Workbook: Chapter 11: Audio Data Engineering, Dataset Curation & Multimodal Pretraining

🌐 [简体中文](../exercises/ex11_data-engineering-and-multimodal-pretraining.md) ｜ **English**

> This companion workbook collects all **8** zero-GPU exercises and progressive solutions (`E11-01–E11-08`) for [Chapter 11: Audio Data Engineering, Dataset Curation & Multimodal Pretraining](../chapters_en/11_data-engineering-and-multimodal-pretraining.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 11: Audio Data Engineering, Dataset Curation & Multimodal Pretraining](../chapters_en/11_data-engineering-and-multimodal-pretraining.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch11`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch11 --list`

---

### 11.6.2 Eight Zero-GPU Hands-On Exercises (`E11-01`–`E11-08`)

The standalone pure-NumPy zero-GPU kernel lives in [`data_pretraining.py`](../codes/chapters/ch09/core/data_pretraining.py) with its unified CLI runner in [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py). The chapter covers `E11-01`–`E11-08` while the CLI includes four additional extension labs `E11-09`–`E11-12` (inspect with `--list`):

```bash
# Run all 12 labs (8 textbook exercises + 4 CLI extensions)
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --lang en
# Run one exercise with step-by-step intermediate variable trace (e.g., E11-01)
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-01 --trace --lang en
# Filter by difficulty tier or export deterministic JSON
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --tier 2 --trace --lang en
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --json --lang en
```

Five core production exercises (`E11-01`, `E11-02`, `E11-04`, `E11-07`, `E11-08`) appear expanded below, and three focused topical exercises (`E11-03`, `E11-05`, `E11-06`) reside in the collapsible drawer that follows.

| Exercise Tier | IDs | Target Section and Equations | Learning Objective and Skill Focus |
|---|---|---|---|
| **T1 Warmup** | `E11-01` | §11.1, Eqs. `(11-1)`–`(11-2)` | Quantify speech bit efficiency, Chinchilla scaling tax, and SALAD KL gradient |
| **T2 Derivation** | `E11-02`–`E11-04` | §11.2–§11.4.1, Eqs. `(11-3)`–`(11-5)` | Hand-derive 10-clip curation funnel, 4-gram MinHash LSH, and 4-layer license gate |
| **T3 Mechanism Lab** | `E11-05`–`E11-07` | §11.4.2–§11.5, Eqs. `(11-6)`–`(11-9)`, `(11-11)`–`(11-12)` | Verify AV sync window, 10-gen synthetic collapse, 4-modality balance, and replay knee |
| **T4 System Design** | `E11-08` | §11.3.3, §11.5.2, Eq. `(11-9)` | Budget ARIA rate-interleaving bounds, WebDataset IOPS throughput, and `varlen` packing |

<a id="e11-01"></a>

#### E11-01: `[T1 Warmup · Paper + Script]` Speech vs. Text Information Density, Scaling-Law Budget, and SALAD Forward KL Alignment

Using a 1,000-hour English baseline (`3.5 tok/s` text, $H_{\mathrm{text}} = 30.0\ \mathrm{bit/s}$) with Eqs. `(11-1)` and `(11-2)`, run three checks. (1) Compare $\eta_{\mathrm{sem}}$, total tokens, and equal-loss compute multiplier across 12.5 Hz 1-codebook ($V=2048$), 12.5 Hz 8-codebook Mimi ($V=2048$), and 50.0 Hz 8-codebook RVQ ($V=1024$). (2) Under $C = 6 N D = 10^{21}\ \mathrm{FLOPs}$ (Chinchilla $E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$), compare pure-text optimal $(N^*, D^*, L^*)$ vs. 50 Hz 8-codebook pure speech. (3) Verify SALAD combined loss and analytic logit-gradient error on the deterministic `(B=4, V=6)` batch ($\lambda_{\mathrm{ce}} = 0.25$). Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-01 --trace --lang en`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: 1,000 h equals $3.6 \times 10^6\ \mathrm{s}$ (`12.60M` text tokens); $V = 2048 \Rightarrow 11\ \mathrm{bit/token}$ and $V = 1024 \Rightarrow 10\ \mathrm{bit/token}$; remember to multiply by codebook depth $Q_{\mathrm{eff}}$.
- **Information density summary**: 12.5 Hz 1-codebook gives `137.5 bit/s`, `45.00M` tokens, $\eta_{\mathrm{sem}} = 21.82\%$ (**`4.5833×`**); 12.5 Hz Mimi gives `1,100.0 bit/s`, `360.00M` tokens, $\eta_{\mathrm{sem}} = 2.73\%$ (**`36.6667×`**); 50 Hz 8-codebook gives `4,000.0 bit/s`, `1,440.00M` tokens, $\eta_{\mathrm{sem}} = 0.75\%$ (**`133.3333×`**). Compressing 50 Hz 8-codebook to 12.5 Hz 1-codebook cuts budget by **`29.09×`**.
- **Final Answer**: At $C = 10^{21}\ \mathrm{FLOPs}$, pure text yields $N^* = \mathbf{1.8242\ \mathrm{B}}$, $D^* = \mathbf{91.3634\ \mathrm{B}}$, and $L^* = \mathbf{2.32888}$, whereas 50 Hz pure speech stalls at **`3.04426`** (`6.244 B` effective semantic tokens). SALAD teacher entropy is **`2.1541 bit`**, forward KL **`0.17932`**, CE **`1.17729`**, total loss **`0.47364`**, and analytic vs. central finite-difference error **`1.556e-12`**.

</details>

<a id="e11-02"></a>

#### E11-02: `[T2 Derivation · Paper + Script]` 10-Clip Emilia `S1–S6` Wild-Audio Curation Funnel and DNSMOS Proxy Error

Run `S1–S6` on the 10 simulated clips `C01`–`C10` (`180.0 s` / `0.0500 h`) from §11.3.1 (clipping `<0.10%`, post-sep `SNR >= 2 dB`, overlap `<= 0.20`, duration `3–30 s`, `DNSMOS >= tau_dns` and `SNR >= 10 dB`, `WER <= 0.25`). (1) At $\tau_{\mathrm{dns}} = 3.0$, trace per-stage retention, $r_k$, Eq. `(11-3)` product identity, and precision/recall/F1. (2) Sweep $\tau_{\mathrm{dns}} \in \{2.0, 2.5, 3.0, 3.5, 4.0\}$ and compute Eq. `(11-4)` false-rejection rates for $q = 3.20$ ($\sigma_q = 0.18$) at `3.0` vs. `3.5`. (3) Compute clean hours from `500,000 h` raw crawl with pass ratios `(0.95, 0.97, 0.76, 0.75, 0.78, 0.88)`. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-02 --trace --lang en`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: Run separation before scoring (`C02` climbs from `2.45` to `3.45` in `S2`); false-rejection rate equals $1 - \Phi((q - \tau_{\mathrm{dns}})/\sigma_q)$.
- **Key Step**: At $\tau_{\mathrm{dns}} = 3.0$, cumulative retention traces `180.0 → 165.0 → 149.0 → 127.0 → 125.0 → 85.0 → 65.0 s` (`0.018056 h`, retaining `C02/C09/C10`), giving **`36.1111%`** total survival (product identity holds to machine precision) and precision/recall/F1 all **`1.0000`**.
- **Final Answer**: Sweep precision/recall pairs are `2.0` (`60.0%/100.0%`), `2.5` (`75.0%/100.0%`), **`3.0` (`100.0%/100.0%`, `q=3.20` false-reject `13.33%`)**, `3.5` (`100.0%/33.33%`, `C02/C09` dropped, Eq. 11-4 false-reject **`95.22%`**), and `4.0` (`0.0%/0.0%`). The `500,000 h` budget yields **`180,267.52 h`**.

</details>

<a id="e11-04"></a>

#### E11-04: `[T2 Derivation · Paper + Script]` 6-Source Multimodal 4-Layer License Taint and Decontamination Audit

Apply §11.2.2 screening rules with LibriSpeech expanded to `960 h`, totaling `128,522.3 h` across six sources (`LibriSpeech 960`, `Emilia 101,654`, `WenetSpeech 10,000`, `AudioSet 5,800`, `GigaSpeech 10,000`, `FSD50K 108.3 h` at `78%` clean). Also audit 6 candidate clips containing 1 exact test copy and 1 different utterance from the same test speaker (voiceprint cosine `0.999`, cutoff `0.75`). Compute naive mixing safety, filtered commercial clean share, and two-stage residual leakage. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-04 --trace --lang en`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: License taint is logical `AND`; once LSH removes the exact copy, the remaining denominator drops to `5` (`1/5 = 20.00%`, not `1/6`).
- **Key Step**: `naive_mix_commercial_safe = False` (`1` `PASS`, `1` `CONDITIONAL_FILTER`, `4` `BLOCK`). Unfiltered clean hours are `960.0 h`; adding filtered `FSD50K` (`84.474 h`) gives **`1,044.474 h`** (**`0.8127%`**, blocking `127,477.826 h`). Script field `extension_five_sources` additionally audits a 5-source `741,000 h` pool retaining `96,034 h` (`12.96%`).
- **Final Answer**: Raw leakage `2/6 = 33.33%` drops to **`1/5 = 20.00%`** after clip-level LSH alone, then reaches **`0.00%`** across the 4 survivors after speaker clustering at cosine `0.75` (raising the cutoff to `1.0` misses the same speaker and leaves `20.00%`).

</details>

<a id="e11-07"></a>

#### E11-07: `[T3 Mechanism Lab · Paper + Script]` Four-Modality Loss Reweighting, Temperature Mixing, and Text-Replay Pareto Knee

Verify Eqs. `(11-8)`, `(11-11)`, `(11-12)`, and §11.5.3's replay drift-suppression bound together. (1) Compare text+audio gradient shares and boosts across $\gamma \in \{0, 0.5, 1.0\}$ on `35/0/125/5120` and `40/125/2560` batches. (2) Sweep $\rho_{\mathrm{txt}} \in \{0.00, 0.10, 0.25, 0.50, 0.75, 1.00\}$ for text accuracy, voice tax, bimodal harmonic mean, and parameter drift bound (scaling with $1-\rho_{\mathrm{txt}}$ and dampened by isolation $\mu_{\mathrm{iso}}$; cf. MoLoRA $\mu_{\mathrm{iso}} \to \infty$). (3) Compute rare-dialect oversampling multipliers on `[50%, 25%, 15%, 8%, 2%]` at $T_{\mathrm{mix}} = 2, 3$. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-07 --trace --lang en`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: Exclude absent modality `img = 0` from $\mathcal{M}_{\mathrm{act}}$ first to prevent $0^{-\gamma}$ singularities; with $\omega_m \equiv 1$, shares scale as $N_m^{1-\gamma}$.
- **Key Step**: On `35/0/125/5120`, video takes `96.97%` at $\gamma = 0$ (text+audio `3.03%`), rising to **`19.29%`** at $\gamma = 0.5$ and `33.33%` per active modality at $\gamma = 1.0$. On `40/125/2560`, text+audio rises from `6.06%` to **`25.70%`** (**`4.2451×`** boost).
- **Final Answer**: At $\rho_{\mathrm{txt}} = 0$, text falls to **`34.35%`** (`-43.65 pp` voice tax) and the bound diverges; `0.10` gives bound **`1.4445`**; `0.50` gives text **`64.49%`**, audio **`78.20%`**, harmonic mean **`70.69%`**, and bound **`0.1625`**. The fine-grid optimum is **$\rho_{\mathrm{txt}}^* = 0.55$** (peak harmonic **`70.86%`**), while MoLoRA sets drift strictly to **`0.0`**. The `2%` rare dialect lifts **`3.50×`** (`7.01%`) at $T_{\mathrm{mix}} = 2$ and **`5.11×`** (`10.21%`) at $T_{\mathrm{mix}} = 3$.

</details>

<a id="e11-08"></a>

#### E11-08: `[T4 System Design · Paper + Script]` ARIA Adaptive Rate Interleaving and WebDataset / `varlen` Packing Calculator

Budget three systems metrics. (1) **ARIA (Eq. `11-9`)**: at $f_r = 12.5\ \mathrm{Hz}$, four chunks of $n_{\mathrm{txt}} = 4$, clamp `[2.0, 6.0]`, rates `(5.0, 3.5, 1.5, 8.0) tok/s`, find per-chunk audio tokens, total length, and worst wait. (2) **Storage throughput**: on `100,000` clips of `256 KiB`, compare POSIX (`3` IOPS/file, `3,000 IOPS` cap) vs. WebDataset (`1,000` clips/shard, `1,200 MiB/s`, `0.5 ms` open). (3) **`varlen` packing**: on `[4, 6, 5, 40] s` (`12.5 Hz`) and `512` heavy-tailed clips (`2048` bins), check waste, speedup, and cross-sample leakage. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-08 --trace --lang en`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: ARIA applies ceiling $\lceil \cdot \rceil$ (Chunk 2 yields `15`); first-fit decreasing `[500, 75, 63, 50]` produces prefix sums `cu_seqlens`.
- **Final Answer**: (1) ARIA allocates **`[10, 15, 24, 8]`** (total **`73`** tokens), cutting worst single-chunk wait from **`2,720.0 ms`** to **`1,920.0 ms`**. (2) WebDataset drops metadata ops from `300,000` to `100` (**`3,000×`** reduction), lifting throughput from **`250.00 MiB/s`** to **`1,197.13 MiB/s`** (**`4.7885×`** speedup). (3) The 4-clip toy incurs **`65.60%`** naive waste, `cu_seqlens = [0, 500, 575, 638, 688]`, and **`3.8154×`** attention speedup; on `512` heavy-tailed clips, waste drops from **`69.35%`** → 8-bucket **`17.13%`** (`4.40×`) → `varlen` **`2.15%`** (`67.21 pp` net drop, **`6.57×`** speedup) with exact **`0.0`** cross-sample leakage.

</details>

<details>
<summary>Extended Exercises: Acoustic Deduplication, Audiovisual Sync, and Recursive Synthetic Collapse (3 Exercises: E11-03, E11-05, E11-06)</summary>

<a id="e11-03"></a>

#### E11-03: `[T2 Derivation · Paper + Script]` Audio-Token 4-Gram Shingle Jaccard and MinHash LSH Band Recall Curves

Given $A = (12, 45, 7, 99, 3, 18, 42, 7, 55, 11)$, $B = (12, 45, 7, 99, 3, 18, 42, 7, 55, 88)$, and $C = (91, 4, 62, 18, 42, 7, 55, 33, 8, 19)$, compute exact 4-gram Jaccard similarities and use Eq. `(11-5)` to compare Setup A ($b=16, r=8$) vs. Setup B ($b=32, r=4$) at $s \in \{0.85, 0.80, 0.75, 0.30\}$. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-03 --trace --lang en`.

- **Reference Answer**: $s(A, B) = 6/8 = \mathbf{0.750000}$ and $s(A, C) = 1/13 = \mathbf{0.076923}$; 128-hash empirical estimates are $\hat{J}(A, B) = \mathbf{0.7578}$ (`1/16` band matched) and $\hat{J}(A, C) = 0.0625$ (`0/16` bands). Setup A gives $s^* = \mathbf{0.707107}$ and $P_{\mathrm{hit}} = \mathbf{99.3842\% / 94.7049\% / 81.5070\% / 0.1049\%}$. Setup B gives $s^* = \mathbf{0.420448}$ and $P_{\mathrm{hit}} = 0.999999999945 / 0.9999999525 / 0.9999948294$, but false hits at $s = 0.30$ spike to **`22.9145%`**.

<a id="e11-05"></a>

#### E11-05: `[T3 Mechanism Lab · Script]` Synchformer 5-Lag Audiovisual Alignment Filter and ITU-R BT.1359 Sync Window

Build `25 fps`, 80-frame 16-D audiovisual streams via Eq. `(11-6)` for 5 talking-head videos at lags $\tau_{\mathrm{lag}} \in \{-240, -120, 0, +80, +200\}\ \mathrm{ms}$ (audio-lead offsets $\Delta_{\mathrm{AV}} \in \{+240, +120, 0, -80, -200\}\ \mathrm{ms}$, noise std `0.35`) plus 1 off-screen voiceover, gated by $\Delta_{\mathrm{AV}} \in [-125, +45]\ \mathrm{ms}$ and `SyncMargin >= 0.20`. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-05 --trace --lang en`.

- **Reference Answer**: All 5 true lags recover 100% exactly (minimum margin **`0.8986`**, `0 ms` peak `0.9383`, `+80 ms` peak `0.9416`); the ITU mask is `[False, False, True, True, False]`, passing only `0 ms` and `+80 ms` lag (`n_passed = 2`). The off-screen voiceover has a spurious peak at `+80 ms` (`0.026`), yet **`SyncMargin = 0.0205 < 0.20`** routes it cleanly to **`ROUTE_AUDIO_ONLY`**.

<a id="e11-06"></a>

#### E11-06: `[T3 Mechanism Lab · Paper + Script]` Recursive Synthetic Model Collapse Gen 0 to Gen 10 Evolution and Fixed Point

Under Eq. `(11-7)` with $\sigma_0^2 = 1.0, \gamma_{\mathrm{dec}} = 0.85, n_{\mathrm{eff}} = 100$, track 10-generation trajectories and steady-state fixed points for $\rho_{\mathrm{real}} \in \{0.00, 0.25, 0.50\}$, and verify the $\alpha = 0.82$ case at Gen 8 ($\rho = 0$) and steady state ($\rho = 0.30$). Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-06 --trace --lang en`.

- **Reference Answer**: $\alpha_{\mathrm{eff}} = \mathbf{0.8415}$; at $\rho = 0.00$, Gen 10 is **`0.178050`** and fixed point **`0.000000`**; at $\rho = 0.25$, Gen 10 is **`0.680968`** vs. fixed point **`0.677736`** (gap `0.003231`); at $\rho = 0.50$, Gen 10 is **`0.863209`** vs. fixed point **`0.863185`** (gap `2.40e-05`); closed-form and recursive trajectories match to machine precision. At $\alpha = 0.82$, Gen 8 ($\rho = 0$) is **`20.4414%`** and steady state ($\rho = 0.30$) is **`70.4225%`**.

</details>

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Escape the 100× Audio-Only Cold-Start Scaling Tax**: Initialize from a pretrained text backbone, pair low-frame-rate semantic codebooks, and add cross-modal forward-KL distillation to bring compute efficiency back to text-scale economics.
> 2. **Gate Ingestion on Four-Layer Licensing, the `3.0` Quality Knee & Two-Tier Decontamination**: Enforce `L1 code / L2 teacher weights / L3 raw audio / L4 consent` per shard; keep main `DNSMOS` near `3.0` so emotional paralinguistics survive; pair acoustic MinHash LSH with speaker-disjoint splits, and retain `25%–50%` human anchors in synthetic mixes to block prosody collapse.
> 3. **Joint Training Relies on `varlen` Packing, Balanced Loss & 50% Text Replay**: Sequential shards plus `cu_seqlens` zero-pad packing eliminate ~70% padding waste; set $\gamma = 0.5$ to stop video token flooding, tune $T_{\mathrm{mix}} \in [1.5, 3.0]$ for scarce pools, and hold `45%–55%` pure-text replay during Stage-2 unfreezing (or freeze with MoLoRA).
>
> **Handbook Bridges and Next-Chapter Navigation**: For end-to-end bilingual curation, acoustic MinHash, four-layer licensing, and `ms-swift` LoRA execution, proceed to **[HB-07 Workshop 3](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-03)**; consult the **[Ecosystem Dashboard](../site_en/ecosystem.html#tab-license)** and **[HB-06 §1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1)** for the 88-corpus ledger and **[HB-03 §4](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-4)** for distributed curation scripts. Next, move into **[Chapter 12: Multimodal SFT, Anti-Forgetting Defenses, and Offline Preference Optimization](../chapters_en/12_multimodal-sft-and-preference.md)**, followed by **[Chapter 13](../chapters_en/13_audio-reinforcement-learning.md)** on online audio reinforcement learning and full-duplex `DuplexPO`.

---

<a id="cap-11"></a>

### CAP-11: `[System Design]` 1M-Hour Multimodal Curation, Decontamination & Lhotse Pretraining Pipeline

> **Back to Core Theory**: Review [Chapter 11 §11.3 Curation Funnel & Packing](../chapters_en/11_data-engineering-and-multimodal-pretraining.md#sec-11-3) and [§11.5 Four-Modality Pretraining & Mixing](../chapters_en/11_data-engineering-and-multimodal-pretraining.md#sec-11-5) before completing the architecture trade-offs and sizing budget.

**Scenario & Hard Constraints**: Your team acquired `1M hours` of multilingual web podcasts, BGM-backed speech, and dual-speaker short videos mixing `CC-BY-4.0` and `CC-BY-NC-4.0` sources. Starting from an existing 7B text backbone, design a commercially clean omni pretraining pipeline with four hard gates: zero non-commercial taint, quantified clean-hour yield, preserved emotional paralinguistics, and protected text reasoning with zero cross-clip bleed or eval leakage.

**Deliverables**:
1. **Four-Layer License Gate & Dual-Track Curation**: Define automated `L1–L4` CI manifest fields (reference [HB-06 §3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3)), estimate net clean hours after `S1–S6` curation plus `S7` dedup on `1M h`, and set separate `DNSMOS` thresholds for general and expressive tracks.
2. **Two-Tier Decontamination & Zero-Pad Packing**: Specify `b=16, r=8` 4-gram acoustic MinHash LSH and speaker-disjoint cosine filtering. Architect WebDataset `.tar` shards (1,000 clips/shard), Lhotse 8-bucket dynamic sampling, and FlashAttention `varlen` (`cu_seqlens` plus per-segment RoPE resets; scripts in [HB-03 §4](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-4)).
3. **Five-Stage Freeze/Unfreeze & Mixing Schedule**: Specify module freeze/unfreeze states across Stages 1–5, four-modality loss exponent $\gamma$, domain temperature $T_{\mathrm{mix}}$, and pure-text replay share $\rho_{\mathrm{txt}}$.

**Two Failure Drills (Required)**:
- **Failure Drill A (Over-Strict Gate + Recursive Synthetic Loop)**: Data engineers raise `DNSMOS` uniformly to `3.6`, while running 6 recursive generations of synthetic speech with transcript-only dedup to inflate hours. Explain both resulting acoustic degradations quantitatively and give the exact fix.
- **Failure Drill B (Video Drowning + Missing `cu_seqlens` + Low Text Replay)**: In Stage 2 four-modality training, the team uses raw token averaging ($\gamma = 0$), drops `cu_seqlens` during packing, and cuts text replay to `5%`. Diagnose all three concurrent failures and prescribe each fix.

<details><summary>Grading Rubric & Reference Blueprint (100-Point Rubric)</summary>

| Dimension | Points | Full-Credit Core Criteria | Major Deduction Red Lines |
|---|---:|---|---|
| **1. Four-Layer License & Yield Budget** | 20 pts | Enforce logical-AND `L1 code / L2 teacher weights / L3 raw audio / L4 consent` per shard (pin `Emilia-YODAS/`, use `Streaming Sortformer v2` or `pyannote 3.1`); budget `25%–36%` `S1–S6` yield (`~28%` post-dedup) on `1M h`; split `DNSMOS = 3.0` (main) vs. `2.6` (expressive + spot-listening) | Approve a repo solely on `MIT` code license, or omit the `3–4×` raw crawl overhead budget (`>= 10` pts off) |
| **2. Two-Tier Decontamination & `varlen` I/O** | 20 pts | Pair 4-gram acoustic MinHash ($b=16, r=8, s^* \approx 0.71$) against re-encoded reposts with speaker cosine clustering ($\ge 0.75$ edges; strict `> 0.85` veto) against same-speaker leaks; use WebDataset `.tar` (`3,000×` fewer IOPS) and `varlen` (`69.4% -> ~2%` padding) | Deduplicate only by filename, MD5, or transcripts while omitting speaker-disjoint splitting (`>= 10` pts off) |
| **3. Five-Stage Curriculum & Mixing** | 20 pts | Avoid the 133× textless cold-start tax via text init, low-rate codebooks, and forward KL; freeze text in Stage 1, unfreeze with `45%–55%` text replay in Stage 2, freeze Thinker in Stage 3; set $\gamma = 0.5$ and keep $T_{\mathrm{mix}} \in [1.5, 3.0]$ below the 4-epoch overfitting line | Unfreeze all parameters in Stage 1, or push $T_{\mathrm{mix}} \ge 5.0$ and overfit rare pools (`>= 10` pts off) |
| **4. Failure Drill A Triage** | 20 pts | Show `DNSMOS = 3.6` crosses the `3.5` cliff, slashing expressive survival (`>95%` false rejection on warm `q=3.2` speech); show 6 pure-synthetic generations at `20%` shrink drop variance to $0.8^6 \approx 26\%$; restore dual-track gates and hold `25%–50%` human anchors with tail-diversity audits | Miss the `3.5` false-rejection cliff, or try to fix recursive collapse by adding more synthetic volume (`>= 10` pts off) |
| **5. Failure Drill B Triage** | 20 pts | Diagnose all three faults: $\gamma = 0$ hands `~97%` weight to video (fix: $\gamma = 0.5$ for `6.4×` boost); missing `cu_seqlens` leaks `80%–87.5%` cross-clip attention causing timbre bleed (fix: block-diagonal mask + segment RoPE reset); `5%` replay triggers long-run text collapse (fix: `50%` replay or MoLoRA; [HB-07 Workshop 3](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-03)) | Miss any of the three concurrent faults or omit per-segment RoPE resets (`7` pts off per omission) |

</details>

---
