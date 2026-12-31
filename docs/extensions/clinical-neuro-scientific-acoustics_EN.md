# Web Extension Module: Clinical, Neuro-BCI, Bioacoustic, and Industrial Acoustics

🌐 [简体中文](clinical-neuro-scientific-acoustics.md) ｜ **English**

> **Web-Only Publication Notice (Excluded from Printed PDFs)**: This standalone extension page is published only on the course site and excluded from the nine-volume GitHub Releases PDF editions indexed in `dist/PDF_MANIFEST.json`. It condenses four cross-disciplinary domain-shift tracks while preserving all five legacy empirical figures and three anatomical/mechanism vector diagrams. Two reusable mechanisms live in the core textbook: **adaptive stuttering silent-block hangover** in [Chapter 18, §18.4.3](../../chapters_en/18_full-duplex-16step-webrtc-svad.md#sec-18-4-3) and **Coppock et al. (2024) within-class orthogonal device de-confounding** in [Chapter 31, §31.4.1](../../chapters_en/31_eval-principles-anti-shortcuts.md#sec-31-4-1). Zero-GPU NumPy kernels and ten WAV probes live in [`codes/chapters/ch19/`](../../codes/chapters/ch19/chapter19_experiments.py) (run `.venv/bin/python scripts/omni_lab.py run E20-01` through `E20-11` [legacy compatible IDs]).

![Figure EXT-1 (Legacy Fig. 138): Four orthogonal domain-shift axes breaking clean adult speech tokenizer biases](../../figures_en/fig138_concept_four_domain_shift_axes.png)

*Figure EXT-1 summarizes why speech foundation models fail outside fluent adult airborne speech (`80 Hz–8 kHz`): sampling rates, endpointing hangovers, and confounding audits must match the target sensing physics.*

---

## 1. Dysarthric Accessibility: `VSA` Collapse, `FCR` Rise, and Clinical De-Confounding

In dysarthria, restricted tongue and jaw motion pulls `/a/, /i/, /u/` toward the neutral schwa in the $(F_1, F_2)$ plane, while slow speaking rates (such as `48 WPM`) exceed `40 s` and lose `31.4%` of tail words under fixed `30 s` encoder windows. Articulation clarity is tracked by **Vowel Space Area (VSA)** and the vocal-tract-length-invariant **Formant Centralization Ratio (FCR)** (`E20-02`):

$$\mathrm{VSA} = \frac{1}{2}\Big|F_{1i}(F_{2a}-F_{2u}) + F_{1a}(F_{2u}-F_{2i}) + F_{1u}(F_{2i}-F_{2a})\Big|, \qquad
\mathrm{FCR} = \frac{F_{2u} + F_{2a} + F_{1i} + F_{1u}}{F_{2i} + F_{1a}}$$

Here $F_{1v}$ and $F_{2v}$ are the first two formants (`Hz`) for $v \in \{a, i, u\}$; total collapse drives $\mathrm{VSA} \to 0$ and $\mathrm{FCR} \to 2.0$. Healthy anchors `(730,1090)/(270,2290)/(300,870) Hz` give **`VSA = 308,600 Hz²`** and **`FCR = 0.838`**, whereas moderate-to-severe dysarthria drops `VSA` to `59,700–46,200 Hz²` (`80.7%–85.0%` loss) and raises `FCR` to `1.342–1.397`.

![Figure EXT-1b (Mechanism Vector): Sagittal vocal-tract resonance anatomy and dysarthric Vowel Space Area (VSA) centralization](../../figures_en/svg/svg_ch20_vocal_tract_vsa.svg)

*Figure EXT-1b traces how glottal excitation and oral/pharyngeal cavities govern formants $(F_1, F_2)$, contrasting healthy versus dysarthric `/i, a, u/` vowel triangles shrinking by `85.0%`.*

For `1.0–2.0 s` stuttering silent blocks, fixed `600 ms` VAD cuts off `75.0%` of utterances; coupling syntactic incompleteness with disfluency detection (`SEP-28k`, `arXiv:2102.12394`) per [Chapter 18, §18.4.3](../../chapters_en/18_full-duplex-16step-webrtc-svad.md#sec-18-4-3) extends hangover to `2,000 ms` and lowers cutoffs to `4.5%`. Respiratory screening (`Google HeAR` `arXiv:2403.02522`, `OPERA` `arXiv:2406.16148`, `UIUC SAP` `arXiv:2507.22047`) remains strictly non-diagnostic and requires the three-way speaker/device/hospital split and orthogonal de-confounding in [Chapter 31, §31.4.1](../../chapters_en/31_eval-principles-anti-shortcuts.md#sec-31-4-1) to prevent cross-hospital AUC collapse (`0.865` to `0.107`).

![Figure EXT-2 (Legacy Fig. 81): Stuttering VAD interruption rescue and clinical device-confounding AUC collapse](../../figures_en/fig81_ch18_stutter_vad_and_clinical_confound.png)

---

## 2. Real-Time `10 ms` BCI Synthesis and `SPARC / Sylber 2.0` Articulatory Coding

Neural speech prostheses cross both airborne microphone limits and utterance buffering delays. With `256`-channel intracortical microelectrodes, UC Davis (*Nature*, `doi:10.1038/s41586-025-09127-3`) achieved **`10 ms` causal synthesis**, supporting live pitch inflection and singing; Stanford (*Cell*, `doi:10.1016/j.cell.2025.06.015`) decoded silent inner speech behind a `> 98%`-accurate privacy unlock codeword; and UCSF `ECoG` cut first-sound latency `17.3×` from `3,630 ms` to **`210 ms`** at `80 ms` steps (`E20-05`).

![Figure EXT-2b (Mechanism Vector): Speech motor cortex map (6v / 4 / 55b), five-tier neural sensor ladder, and 2025 speech-BCI breakthroughs](../../figures_en/svg/svg_ch20_bci_cortex_sensors.svg)

*Figure EXT-2b maps the left-hemisphere speech motor targets (`6v / 4 / 55b`) and the invasiveness-versus-resolution sensor ladder alongside the 2025 `10 ms` prosodic synthesis and gated inner-speech breakthroughs.*

Because vocal-tract muscle inertia caps motion at `5–15 Hz`, **SPARC** (`arXiv:2406.12998`) stabilizes ill-posed acoustic-to-articulatory inversion with second-order acceleration smoothing (`E20-06` RMSE drops from `0.759` to `0.264`) to emit `50 Hz / 14`-D kinematics, and **Sylber 2.0** (`arXiv:2410.07168`, `arXiv:2601.22306`) compresses syllable segments `11.1×` to **`4.5 Hz` (`54 bps`)**.

![Figure EXT-3 (Legacy Fig. 139): Silent neural ECoG/sEMG decoding, SPARC/Sylber coding, and bio/industrial shifts](../../figures_en/fig139_concept_neuro_sparc_bioacoustics.png)

---

## 3. Long-Tailed Bioacoustics and the `Perch 2.0` Bittern Lesson

Birdsong (`3–12 kHz`) and marine ultrasound break `16 kHz / 80-Mel` speech front-ends: at `6 kHz`, an `80-Mel` bin widens **`6.70×`** to `208.4 Hz`, and unguarded `8 kHz` downsampling aliases a `6.2 kHz` chirp to `1,800 Hz` (`E20-08`). Wideband bioacoustics therefore requires `>= 32 kHz` sampling and PCEN wind-noise suppression.

Trained on `14,597` terrestrial species via fine-grained supervision and self-distillation, Google's **`Perch 2.0`** (`arXiv:2508.04665`, `arXiv:2512.03219`) demonstrated the **Bittern Lesson**: fine-grained species classification sustains a full-rank acoustic manifold (`E20-09` effective rank $r_{\mathrm{eff}} = 16.0$ vs. `2.18`), lifting unseen marine `5-shot` accuracy from `55.3%` to **`98.7%`**. Compare [`bio_birdsong_real.wav`](../../assets/audio/real_voice/downloaded/bio_birdsong_real.wav) with [`ch19_birdsong_aliased_8k.wav`](../../codes/chapters/ch19/audio/ch19_birdsong_aliased_8k.wav).

![Figure EXT-4 (Legacy Fig. 82): 80 ms streaming ECoG latency comparison and 8 kHz Nyquist birdsong aliasing](../../figures_en/fig82_ch18_neuro_bio_domain_shift.png)

---

## 4. Industrial Diagnostics: `CWRU` `BPFO` Hilbert Envelope and `Case-12` Track A Index

Outer-race bearing spalling excites a `2–6.5 kHz` housing resonance periodically, acting as an AM carrier buried in shaft harmonics under raw low-frequency FFT. Pure rolling kinematics yields the **Ball Pass Frequency Outer (BPFO)**:

$$\mathrm{BPFO} = \frac{N_b}{2}\,f_{\mathrm{shaft}}\left(1 - \frac{d_b}{D_p}\cos\alpha_c\right)$$

Here $N_b$ is ball count, $f_{\mathrm{shaft}}$ is shaft frequency (`RPM/60`), $d_b$ and $D_p$ are ball and pitch diameters, and $\alpha_c$ is contact angle. Band-passing, Hilbert envelope extraction $\lvert x_{\mathrm{bp}} + \mathrm{j}\mathcal{H}\{x_{\mathrm{bp}}\}\rvert$, and DC-removed FFT isolate the fault harmonics cleanly:

| Diagnostic & Code Index | Parameters / Repository Path | Measured Metrics & Takeaway |
|---|---|---|
| **`Case-12` Track A (`CWRU` SKF 6205)** | `1,796 RPM`, 9 balls, $d_b/D_p \approx 0.2034$ | Theoretical `BPFO = 107.3 Hz` hits `135.mat` peak **`107.8 Hz`**; `1× BPFO` SNR `8.0 → 52.0 dB` |
| **Bundled Bearing Audio Probes** | [`ind_machine_healthy_real.wav`](../../assets/audio/real_voice/downloaded/ind_machine_healthy_real.wav) / [`ind_machine_fault_real.wav`](../../assets/audio/real_voice/downloaded/ind_machine_fault_real.wav) | Raw kurtosis jumps `2.79 → 6.73` with `17.3×` RMS rise (derived WAVs in `codes/chapters/ch19/audio/`) |
| **DCASE Task 2 Shift (`E20-11`)** | `arXiv:2406.07250`, `2506.10097`, `2606.01578` | Quiet-axis shift drops $\mathrm{pAUC}_{0.1}$ to `0.696`; `16`-shot dual-center recovers **`0.9997`** (dual-mic `0.994`) |
| **Zero-GPU Code Package** | [`codes/chapters/ch19/chapter19_experiments.py`](../../codes/chapters/ch19/chapter19_experiments.py) | Covers `E20-01`–`E20-11` (`VSA/FCR`, `SPARC`, `Perch 2.0`, `BPFO` envelope, and `DCASE` shift) |

![Figure EXT-4b (Mechanism Vector): Rolling-bearing outer-race fault (BPFO) periodic impulse cross-section and Hilbert envelope diagnosis chain](../../figures_en/svg/svg_ch20_bearing_bpfo_envelope.svg)

*Figure EXT-4b illustrates how an SKF 6205 outer-race spall excites `2–6.5 kHz` periodic impulses and how bandpass plus Hilbert demodulation isolates `107.8 Hz` (theoretical `BPFO = 107.3 Hz`) against CWRU `97.mat` and `135.mat` kurtosis.*

![Figure EXT-5 (Legacy Fig. 82b): DCASE 2025 bearing regime-shift collapse, 16-sample dual-center recovery, and DCASE 2026 dual-mic spatial noise cancellation pAUC](../../figures_en/fig82b_ch18_industrial_dcase_shift.png)
