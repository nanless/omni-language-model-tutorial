# Chapter 8 · ASR Engineering, Word-Level Forced Alignment, Failure Diagnostics, and Simultaneous Speech Translation

🌐 [简体中文](../chapters/08_asr-engineering-alignment-and-st.md) ｜ **English**

> **Estimated Reading Time**: **50–60 minutes** for a full read from first principles. Engineers who already know ASR modeling and need immediate fixes for silence hallucinations, flickering captions, hotword hijacking, or simultaneous translation lag can navigate directly to the checklists and specimens in **25 minutes**.
>
> **Prerequisites and Hands-On Entry**: Building on the open-weight flagship choices in [Chapter 7 · Flagship ASR Architectures and Frontier Evolution](07_flagship-asr-architectures.md), this chapter bridges offline accuracy and production reliability. It ships with two zero-GPU pure-NumPy kernels—[`g15_ctc_viterbi_forced_align.py`](../codes/kernels/g15_ctc_viterbi_forced_align.py) for forced alignment and [`g14_tcpgen_trie_bias.py`](../codes/kernels/g14_tcpgen_trie_bias.py) for trie hotword biasing—four real annotation specimens ([`03_praat.TextGrid`](../assets/annotations/specimens/03_praat.TextGrid), [`05_stm_ctm_eval.txt`](../assets/annotations/specimens/05_stm_ctm_eval.txt), [`17_hotword_bias_ctm_diff.txt`](../assets/annotations/specimens/17_hotword_bias_ctm_diff.txt), [`08_simul_st_subtitles.vtt`](../assets/annotations/specimens/08_simul_st_subtitles.vtt)), 12 shared-gain diagnostic audio clips, and the interactive metric simulator [`sim12_wer_cer_mer_diff.html?embed=1&lang=en`](../assets/readme/lab/sim12_wer_cer_mer_diff.html?embed=1&lang=en) in §8.2.

Drop an ASR model with `5%` offline WER straight into live customer calls, multi-speaker meetings, or cross-border simultaneous translation, and the first week usually brings a parade of surprises. Captions flicker and rewrite themselves on screen, while ten seconds of silence hallucinate phrases like `"Thanks for watching"`. Hotword lists hijack *"patient opens mouth with labored breathing"* into *"patient Zhang Wei with labored breathing"*, and naive ITN turns *"three to five people"* into `"35 people"`. Worse still, a German simultaneous translator can guess the wrong verb before the clause-final predicate arrives and lock the error permanently.

These incidents all prove one rule: **production quality depends less on a few tenths of backbone WER than on four engineering guardrails wrapped around the recognizer**. They are (1) millisecond **word-level forced alignment** (§8.1), (2) **trie hotword biasing and the post-ASR text stability layer** (§8.2), (3) a reproducible **14-mode production diagnostic playbook** (§8.3), and (4) **simultaneous speech translation and isochronous dubbing** across reordered grammars (§8.4). We break every guardrail down to exact equations, integer hand calculations, runnable kernels, and real annotation files.

---

<a name="sec-8-1"></a>

## 8.1 Five Forced-Alignment Routes and the `G15` CTC Viterbi Algorithm

Subtitle synchronization, speaker-attributed meeting transcripts (`tcpWER`), automatic dataset segmentation, and clinical pause analysis all require more than knowing *which* words were spoken—they need exact `[start_ms, end_ms]` boundaries for every word or phoneme. Given acoustic frames $\mathbf{X} = (\mathbf{x}_1, \dots, \mathbf{x}_T)$ and a known reference or hypothesis sequence $\mathbf{y} = (y_1, \dots, y_U)$, finding each symbol's frame span is **forced alignment**.

<a name="sec-8-1-1"></a>

### 8.1.1 Why Plain Monotonic DTW Corrupts Boundaries: `G15` CTC Viterbi Derivation

When implementing forced alignment for the first time, most engineers reach for **Plain Monotonic Dynamic Time Warping (DTW)**. Its state moves strictly over target indices $u \in \{0, \dots, U-1\}$, staying on $u$ or advancing to $u+1$ each frame to maximize total log-emission score. On real speech, plain DTW fails immediately for one structural reason: **it has no dedicated state to absorb silence and transition frames**.

Real recordings nearly always contain leading silence, inter-word breaths, and trailing pauses. Plain DTW has no choice but to dump `140 ms` of leading silence onto the first word and glue `200 ms` pauses onto neighboring edges. Word spans bloat artificially, sliced training clips drag dead air, and multi-speaker overlap windows drift out of sync.

The fix inserts an explicit blank absorption state `<blank>` (written $\varnothing$) into the trellis via **blank-constrained CTC Viterbi forced alignment**, matching our pure-NumPy kernel [`codes/kernels/g15_ctc_viterbi_forced_align.py`](../codes/kernels/g15_ctc_viterbi_forced_align.py). Expanding length-$U$ target $\mathbf{y}$ into length $S = 2U + 1$ interleaved states $\mathbf{y}' = (\varnothing, y_1, \varnothing, y_2, \dots, y_U, \varnothing)$ (0-based indices $s \in \{0, \dots, 2U\}$) reveals the exact contrast against plain DTW:

$$
\begin{aligned}
V_{\mathrm{DTW}}(t, u) &= \ell_{t, y_u} + \max\!\Bigl(V_{\mathrm{DTW}}(t-1, u),\; V_{\mathrm{DTW}}(t-1, u-1)\Bigr), \\
V_{\mathrm{CTC}}(t, s) &= \ell_{t, y'_s} + \max_{r \in \mathcal{N}_{\mathrm{legal}}(s)} V_{\mathrm{CTC}}(t-1, r), \\
\mathcal{N}_{\mathrm{legal}}(s) &= \begin{cases}
\{s,\; s-1,\; s-2\}, & s \ge 2 \;\wedge\; y'_s \ne \varnothing \;\wedge\; y'_s \ne y'_{s-2}, \\
\{s,\; s-1\} \cap \{0, \dots, S-1\}, & \text{otherwise}
\end{cases}
\end{aligned} \tag{8-1}
$$

Here, $\ell_{t, k}$ is the log-emission score of symbol $k$ at frame $t \in \{0, \dots, T-1\}$, and $V_{\mathrm{DTW}}(t, u)$ and $V_{\mathrm{CTC}}(t, s)$ hold optimal cumulative path scores. Initialization sets $V_{\mathrm{CTC}}(0, 0) = \ell_{0, \varnothing}$ and $V_{\mathrm{CTC}}(0, 1) = \ell_{0, y_1}$ (all other states $-\infty$), and backtracking starts from the higher score between final token $s = S-2$ and trailing blank $s = S-1$.

Focus closely on the skip-two constraint $s-2 \to s$ in the third line of Equation `(8-1)`. Between distinct adjacent symbols such as `"ab"`, frames may jump straight from `'a'` into `'b'` without touching `<blank>`. Between identical adjacent symbols such as `"aa"` or the double `'o'` in `"book"`, **jumping $s-2 \to s$ is forbidden**: the path must spend at least one frame in the separating `<blank>` state or CTC collapsing will merge the pair into one letter. This also fixes the minimum frame requirement: a sequence with $R$ adjacent duplicate pairs requires $T \ge U + R$ frames for any legal alignment to exist.

**Four-Frame Integer Walkthrough on `"aa"` (Exact Match to `G15`)**: Take vocabulary `0 = <blank>, 1 = a`, target `"aa"` (`[1, 1]`), and expanded states `[s=0:<blank>, s=1:a, s=2:<blank>, s=3:a, s=4:<blank>]` ($S=5$). Frame log-emissions are `t=0: [-1, -3]`, `t=1: [-3, -1]`, `t=2: [-1, -3]`, and `t=3: [-3, -1]`. Filling reachable cells frame by frame yields:

| Frame $t$ | $s=0$ (`<blank>`) | $s=1$ (1st `a`) | $s=2$ (required `<blank>`) | $s=3$ (2nd `a`, no $s=1\to 3$ jump) | $s=4$ (tail `<blank>`) |
|---|---:|---:|---:|---:|---:|
| **$t=0$** | **`-1`** (start) | `-3` (start) | $-\infty$ | $-\infty$ | $-\infty$ |
| **$t=1$** | `-1 + (-3) = -4` | **`max(-1,-3) + (-1) = -2`** | `-3 + (-3) = -6` | $-\infty$ ($1\to 3$ blocked) | $-\infty$ |
| **$t=2$** | `-4 + (-1) = -5` | `-2 + (-3) = -5` | **`max(-2,-6) + (-1) = -3`** | `-6 + (-1) = -7` | $-\infty$ |
| **$t=3$** | `-5 + (-3) = -8` | `-5 + (-1) = -6` | `-3 + (-3) = -6` | **`max(-3,-7) + (-1) = -4`** | `-7 + (-3) = -10` |

Comparing legal terminal states $s=3$ (`-4`) and $s=4$ (`-10`) selects optimal score **`-4`** and unique state path **`[0, 1, 2, 3]`**. The first `'a'` pins cleanly to frame `[1, 1]` and the second `'a'` to `[3, 3]`, while leading silence frame `0` and separating frame `2` are absorbed cleanly by `<blank>`.

Two additional checks from `g15_ctc_viterbi_forced_align.py` confirm the contrast. On a 3-frame grid penalizing `<blank>` to `-5` and tokens to `-1`, `"ab"` legally skips $s=2$ for score `-3`, whereas `"aa"` is forced through `<blank>` and drops to `-7`. On a 5-frame `"ab"` clip with leading, middle, and trailing silence, plain DTW forces `'a'` onto frames `[0, 1]` and `'b'` onto frames `[2, 4]`, swallowing all three silence regions, whereas CTC Viterbi pins `'a'` strictly to `[1, 1]` and `'b'` to `[3, 3]`.

<a name="sec-8-1-2"></a>

### 8.1.2 Five Industrial Forced-Alignment Routes Compared

Production teams do not rely on a single aligner; they pick among five established routes according to temporal granularity, language coverage, and verbatim fidelity:

1. **Classic HMM / Kaldi (Montreal Forced Aligner, MFA)**: Uses three-state phone HMMs (GMM-HMM or TDNN-HMM) with a pronunciation lexicon (G2P). It delivers sharp physical **phoneme boundaries** below `20 ms`, remaining the gold standard for phonetics and TTS dataset prep, though out-of-vocabulary terms and code-switching demand manual G2P upkeep.
2. **Meta `MMS_FA` (`arXiv:2305.13516`)**: Runs Equation `(8-1)` CTC Viterbi over a 1,100+ language wav2vec 2.0 romanized-character model. Crucially, it introduces a **`<star>` wildcard token** absorbing unknown noise or unannotated spans at clip edges or mid-recording so one local omission never derails a 30-minute alignment.
3. **`WhisperX` (`arXiv:2303.00747`, BSD-2-Clause code)**: Native Whisper outputs coarse utterance times, and cross-attention DTW drifts under noise. `WhisperX` cleanly decouples dictation from alignment: VAD slices long audio into `<= 30 s` speech chunks for batched `faster-whisper` (boosting throughput and killing silence hallucination), then a lightweight external **wav2vec2 phoneme CTC model** aligns every word before `pyannote` maps speaker tags.

> **Original Paper Architecture Figure (Web/Local View Only, Excluded from Print PDF)**: [Figure 8-1 WhisperX pipeline decoupling VAD pre-segmentation, batched transcription, and phoneme CTC forced alignment (PF-64)](../figures/papers/tier2/PF-64.png)
*Figure 8-1 from Bain et al. (arXiv:2303.00747, Fig. 1, CC BY 4.0, PF-64) illustrates how WhisperX repairs native Whisper timestamp drift using an independent phoneme-level CTC aligner.*

4. **`CrisperWhisper` (`arXiv:2408.16589`, MIT code / Nyra Health non-commercial research weights)**: Standard ASR cleans away hesitation fillers (`"um"`, `"uh"`), stutters, and breath pauses. While tidy for meeting notes, scrubbing disfluencies ruins speech therapy, forensic records, fluency scoring, and frame-accurate audio editing. `CrisperWhisper` adjusts tokenization and fine-tunes on verbatim transcripts with calibrated cross-attention heads, keeping every filler and pause while holding word boundary error near `30 ms`.

![Figure 8-2 CrisperWhisper verbatim transcription and exact pause/filler word-level alignment (PF-31)](../figures/papers/tier1/PF-31.png)

*Figure 8-2 from Wagner et al. (arXiv:2408.16589, Fig. 2, CC BY 4.0, PF-31) contrasts standard cleaned transcripts that swallow pauses and warp neighboring boundaries against verbatim alignment anchoring every filler and silence slot.*

5. **`Qwen3-ForcedAligner-0.6B` (`arXiv:2601.21337`, Apache-2.0)**: Drops phoneme lexicons and character CTC entirely, reusing `Qwen3-ASR`'s `12.5 Hz` AuT encoder inside a compact non-autoregressive slot-prediction model. At inference, start and end timestamp slots wrap every word or character of known text and predict discrete frame indices in one parallel pass, handling Mandarin-English code-switching, dialects, singing with BGM, and long audio far more reliably than monolingual phoneme aligners.

![Figure 8-3 Qwen3-ForcedAligner non-autoregressive parallel slot-filling timestamp predictor (PF-122)](../figures/papers/tier1/PF-122.png)

*Figure 8-3 from Shi et al. (arXiv:2601.21337, CC BY 4.0, PF-122) shows non-autoregressive slot prediction emitting word and character start/end timestamps in parallel without an external pronunciation lexicon.*

| Alignment Route | Core Algorithm and Dependencies | Granularity and Strengths | License and Key Failure Boundary |
|---|---|---|---|
| **Classic HMM / Kaldi (MFA)** | 3-state phone HMM + G2P lexicon | Phoneme level (`< 20 ms`), sharpest physical boundaries | Lexicon-dependent; OOVs, dialects, and code-switching need custom G2P |
| **`MMS_FA` (Meta)** | Romanized char CTC + `<star>` wildcard | 1,100+ languages; `<star>` prevents long-audio drift | Sensitive to romanization quality; char peaks flatten in severe noise |
| **`WhisperX`** | VAD + batched Whisper + wav2vec2 CTC | Mature ecosystem with diarization and batch speed | Monolingual wav2vec2 aligners drift on intra-sentence code-switching |
| **`CrisperWhisper`** | Verbatim fine-tuning + calibrated cross-attention | Preserves fillers, pauses, stutters; top choice for clinical/editing | MIT code, but **standard weights are non-commercial research** |
| **`Qwen3-ForcedAligner`** | 12.5 Hz AuT + parallel NAR slot prediction | Lexicon-free, robust on code-switching and singing, Apache-2.0 | `80 ms` discrete grid step; sub-`10 ms` phonetic cuts still favor HMM |

<a name="sec-8-1-3"></a>

### 8.1.3 Real Annotation Specimens: Praat TextGrid and NIST STM/CTM Timing Traps

Daily engineering triage works directly on standard annotation files. Examine our repository specimen [`03_praat.TextGrid`](../assets/annotations/specimens/03_praat.TextGrid) (`2.640 s` total, containing an 8-interval `words` tier and a 25-interval `phones` tier):

```text
item [1]: name = "words" (xmin = 0.000, xmax = 2.640, size = 8)
  [1] 0.000 - 0.140 : ""          [2] 0.140 - 0.360 : "keep"
  [3] 0.360 - 0.480 : "the"       [4] 0.480 - 0.890 : "budget"
  [5] 0.890 - 1.240 : "under"     [6] 1.240 - 1.680 : "fifty"
  [7] 1.680 - 2.420 : "thousand"  [8] 2.420 - 2.640 : ""
item [2]: name = "phones" (first 4 intervals)
  [1] 0.000 - 0.140 : "sil"       [2] 0.140 - 0.210 : "K"
  [3] 0.210 - 0.300 : "IY1"       [4] 0.300 - 0.360 : "P"
```

Leading silence `0.000–0.140 s` and trailing silence `2.420–2.640 s` appear as empty `""` on the word tier and explicit `sil` on the phone tier, while `"keep"` (`0.140–0.360 s`) divides cleanly into `K` (`70 ms`), `IY1` (`90 ms`), and `P` (`60 ms`). When benchmarking aligners against human TextGrids, track boundary MAE (ms) plus `20 ms / 50 ms` tolerance hit rates. Whenever the first word sticks systematically to `0.000 s` or pauses bloat adjacent words, your pipeline is missing a `<blank>` state or accidentally running plain DTW.

Next inspect our multi-speaker specimen [`05_stm_ctm_eval.txt`](../assets/annotations/specimens/05_stm_ctm_eval.txt), which exposes two classic parser bugs:

```text
;; STM reference format (columns 4 & 5 are Begin_Time and End_Time)
AMI_EN2002a 1 SPK_A 354.750 357.130 <o,f0,male> so we should keep the budget under fifty thousand
AMI_EN2002a 1 SPK_B 356.800 359.450 <o,f0,female> yeah thirty thousand makes more sense for q four

;; CTM hypothesis format (columns 3 & 4 are Begin_Time and Duration — NEVER End_Time!)
AMI_EN2002a 1 356.420 0.340 fifty 0.91
AMI_EN2002a 1 356.810 0.310 thousand 0.38
AMI_EN2002a 1 356.860 0.240 yeah 0.41
```

Remember two hard rules when parsing these files. First, **STM column 5 is an end timestamp (`357.130 s`), whereas CTM column 4 is a duration (`0.310 s`)**. Treating CTM column 4 as an end time breaks every window check in `MeetEval` `tcpWER`. Second, look at the `356.80–357.13 s` barge-in overlap: word confidence plunges from normal `0.95–0.99` down to **`0.38`** (`thousand`) and **`0.41`** (`yeah`). That localized confidence cliff is an ideal trigger for second-pass rescoring or target-speaker extraction.

---

<a name="sec-8-2"></a>

## 8.2 `G14` TCPGen Trie Hotword Biasing and the Post-ASR Text Stability Layer

In clinical consultations, earnings calls, enterprise meetings, and live commerce, general ASR models rarely fail on everyday grammar—they stumble on proper nouns, drug names, acronyms, and speaker names, mangling aspirin (`"a-si-pi-lin"`) into homophones, `"non-GAAP"` into `"non-gap"`, or `"EMEA"` into `"Emilia"`. Dumping hundreds of terms into an LLM system prompt dilutes attention and burns compute, while adding blind positive weights during decoding causes rampant false triggers.

<a name="sec-8-2-1"></a>

### 8.2.1 `G14` TCPGen Trie Pointer Network and `<OOB>` Probability Conservation

**Tree-Constrained Pointer Generator (TCPGen, `arXiv:2109.00627`)** delivers end-to-end biasing across thousands of hotwords while strictly conserving probability mass (implemented in [`codes/kernels/g14_tcpgen_trie_bias.py`](../codes/kernels/g14_tcpgen_trie_bias.py)). Three mechanisms work together: (1) all hotwords are tokenized into subwords and stored in a **subword prefix trie $\mathcal{T}$**; (2) given decoded prefix $\mathbf{y}_{<u}$, the trie returns the valid next-subword set $\mathcal{Y}_{\mathrm{valid}}(\mathbf{y}_{<u})$ in $O(1)$ time; and (3) a pointer network computes attention solely over $\mathcal{Y}_{\mathrm{valid}} \cup \{\langle\mathrm{OOB}\rangle\}$, where **`<OOB>` (Out-Of-Biasing) acts as an escape hatch** whenever the speaker is actually saying an ordinary word.

Many implementations introduce a subtle math bug here: they multiply the raw pointer gate $p_{\mathrm{ptr\_gate}}$ by valid hotword probabilities while discarding or naively renormalizing `<OOB>` mass, either breaking sum-to-1 conservation or overriding ordinary words even when `<OOB>` approaches `1`. `G14` enforces exact **lossless `<OOB>` mass return**:

$$
\begin{aligned}
P_{\mathrm{ptr,raw}}(v) &= \mathrm{softmax}\!\left(\{a_k\}_{k \in \mathcal{Y}_{\mathrm{valid}} \cup \{\langle\mathrm{OOB}\rangle\}}\right)_v, \\
P_{\mathrm{gen}} &= \left(1 - p_{\mathrm{ptr\_gate}}\right) + p_{\mathrm{ptr\_gate}}\, P_{\mathrm{ptr,raw}}(\langle\mathrm{OOB}\rangle), \\
\tilde{P}_{\mathrm{ptr}}(v) &= \begin{cases}
\dfrac{P_{\mathrm{ptr,raw}}(v)}{1 - P_{\mathrm{ptr,raw}}(\langle\mathrm{OOB}\rangle)}, & v \in \mathcal{Y}_{\mathrm{valid}}, \\[6pt]
0, & v \notin \mathcal{Y}_{\mathrm{valid}},
\end{cases} \\
P_{\mathrm{final}}(v) &= P_{\mathrm{gen}}\, P_{\mathrm{base}}(v) + \left(1 - P_{\mathrm{gen}}\right)\, \tilde{P}_{\mathrm{ptr}}(v)
\end{aligned} \tag{8-2}
$$

Here, $P_{\mathrm{base}}(v)$ is the base ASR distribution over full vocabulary $\mathcal{V}$, $p_{\mathrm{ptr\_gate}} \in [0, 1]$ is the raw pointer gate scalar, $P_{\mathrm{ptr,raw}}(\langle\mathrm{OOB}\rangle)$ is raw pointer mass assigned to the escape hatch, $\tilde{P}_{\mathrm{ptr}}(v)$ is the pointer distribution renormalized solely over valid trie tokens, and $P_{\mathrm{gen}}$ is the effective base weight after reclaiming `<OOB>` mass.

Summing $\sum_{v \in \mathcal{V}} P_{\mathrm{final}}(v)$ confirms exact conservation: since both $P_{\mathrm{base}}$ and $\tilde{P}_{\mathrm{ptr}}$ sum to `1`, total mass equals `1.0` identically in every regime. When $\mathcal{Y}_{\mathrm{valid}}$ is empty or $P_{\mathrm{ptr,raw}}(\langle\mathrm{OOB}\rangle) \to 1$, the system collapses cleanly to $P_{\mathrm{gen}} = 1$ and $P_{\mathrm{final}} = P_{\mathrm{base}}$ with zero leakage.

**Quick Numerical Verification (Cases A, B, and C from `G14`)**: Load hotwords `["ka", "li", "for", "nia"]` and `["ka", "car"]` into the trie. After decoding prefix `"ka"`, valid continuations are `{1:"li", 4:"car"}`. Suppose the base ASR misassigns `0.55` to ordinary token `5:"other"` and only `0.15` to true hotword `1:"li"`, with raw gate $p_{\mathrm{ptr\_gate}} = 0.60$:

- **Case A (Hotword Hit)**: Pointer logits assign `3.0` to `"li"`, `0.0` to `"car"`, and `-2.0` to `<OOB>`. Softmax gives $P_{\mathrm{ptr,raw}}(\langle\mathrm{OOB}\rangle) \approx 0.0064$ and $\tilde{P}_{\mathrm{ptr}}(\text{"li"}) \approx 0.9526$, so $P_{\mathrm{gen}} = 0.40 + 0.60 \times 0.0064 \approx \mathbf{0.4038}$. Token `"li"` jumps to $0.4038 \times 0.15 + 0.5962 \times 0.9526 \approx \mathbf{0.6285}$, decisively overtaking `"other"` at $0.4038 \times 0.55 \approx \mathbf{0.2221}$.
- **Case B (`<OOB>` Escape Against False Biasing)**: The speaker genuinely says `"other"`, so the pointer scores `<OOB>` at `8.0` (others `0.0`), giving $P_{\mathrm{ptr,raw}}(\langle\mathrm{OOB}\rangle) \approx 0.9993$. The escape hatch returns $0.60 \times 0.9993 \approx \mathbf{0.5996}$ back to the base model ($P_{\mathrm{gen}} \approx \mathbf{0.9996}$), holding `L1` drift below `0.001` with zero false biasing.
- **Case C (Empty Trie Branch Exact Fallback)**: On prefix `[5]` outside the trie (`valid_tokens = []`), `<OOB>` absorbs `100%` of pointer mass so $P_{\mathrm{gen}} = 1.0$ and $P_{\mathrm{final}} \equiv P_{\mathrm{base}}$ exactly.

| `G14` Scenario | Valid Set $\mathcal{Y}_{\mathrm{valid}}$ | $P_{\mathrm{ptr,raw}}(\langle\mathrm{OOB}\rangle)$ | Returned Mass $p_{\mathrm{ptr}} P_{\mathrm{oob}}$ | Effective Base $P_{\mathrm{gen}}$ | Winner and Sum $\sum P_{\mathrm{final}}$ |
|---|---|---:|---:|---:|---|
| **A. Hotword hit** | `{1:"li", 4:"car"}` | `0.0064` | `0.0038` | `0.4038` | `1:"li"` (`0.6285`), sum `1.0000` |
| **B. `<OOB>` escape** | `{1:"li", 4:"car"}` | `0.9993` | `0.5996` | `0.9996` | `5:"other"` (base kept), sum `1.0000` |
| **C. Empty branch** | `[]` (off-trie) | `1.0000` | `0.6000` | `1.0000` | `5:"other"` (exact base), sum `1.0000` |

Inspecting our specimen [`17_hotword_bias_ctm_diff.txt`](../assets/annotations/specimens/17_hotword_bias_ctm_diff.txt) (anchored to ContextASR-Bench, `arXiv:2507.05727`) illustrates the **three paired checks** every production tuning pass must report:

- **Case A (Positive Hotword Recall)**: Enabling `boost=4.5` rescues three low-confidence entities: misspelled aspirin (`0.44` -> `0.94`), `"non-gap"` (`0.39`) -> `"non-GAAP"` (`0.93`), and `"Emilia"` (`0.42`) -> `"EMEA"` (`0.91`).
- **Case B (Over-Biasing Counterexample · False Biasing)**: That exact `boost=4.5` on the Mandarin clinical phrase *"please check, the patient opens mouth (`zhang-zui`, `0.92`) with labored breathing"* hijacks the high-confidence ordinary phrase `"zhang-zui"` into hotword person name **`"Zhang Wei"` (`0.79`)**. Production hotword QA must therefore always pair **Hotword Recall** with **Near-Homophone False Biasing Rate**.
- **Case C (Punctuation Polarity Flip Hidden by Normalized WER)**: Reference *"No, transfer fifty thousand three hundred yuan to Zhang Wei."* versus hypothesis *"Do not transfer fifty thousand three hundred yuan to Zhang Wei."* (dropping one comma in Mandarin `"bu-yao, gei..."` reverses the entire payment instruction!). Yet a standard normalizer stripping punctuation scores **`0.00%` WER**. Production gates must always pair **Normalized WER** with **Orthographic WER/CER** preserving punctuation, casing, and ITN.

<a name="sec-8-2-2"></a>

### 8.2.2 Endpointing, Hallucination Projection, LCP Stabilization, Semantic ITN, and Code-Switching

Hotword biasing fixes proper nouns, while five surrounding components build a dependable **post-ASR text stability layer**:

**1. Three-Rule Streaming Endpointing and CIF Integration.** Deciding when a speaker finished an utterance to commit `[final]` governs turn-taking feel. Alongside end-to-end EOU models such as `Parakeet-Realtime-EOU`, production stacks combine [Chapter 6 §6.5.1](06_streaming-asr-core-algorithms.md#sec-6-5-1) **CIF (Continuous Integrate-and-Fire, `arXiv:1905.11235`)** (Eq. `6-10`) with logical-OR **three-rule endpointing** (Eq. `6-11`; full walkthrough in [Chapter 6 §6.5](06_streaming-asr-core-algorithms.md#sec-6-5)). Calibrating three thresholds—no-speech timeout $D_{\mathrm{ep},1} = 1.80\ \mathrm{s}$, trailing silence $D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$, and max monologue cap $D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$—with a neural VAD gate upstream avoids cutting natural breaths while blocking ghost triggers during long pauses.

**2. Silence Hallucination Attention Probes and SVD Orthogonal Projection.** Careless Whisper (`arXiv:2402.08021`) and Calm-Whisper (`arXiv:2505.12969`) show that autoregressive silence hallucinations originate in a handful of cross-attention heads losing acoustic grounding during silence.

Beyond placing `Silero VAD` or `FireRedVAD` (`arXiv:2603.10420`) up front and disabling prior-text conditioning across noisy spans, inference layers can run attention probes plus low-rank hallucination subspace projection (`arXiv:2609.04561`):

$$
\begin{aligned}
\mathrm{AUDIORATIO} &= \sum_{j \in \mathcal{A}} w_j, \qquad
\mathrm{AUDIOENTROPY}_{\mathrm{norm}} = -\frac{1}{\ln \lvert \mathcal{A} \rvert}\sum_{j \in \mathcal{A}} \frac{w_j}{\mathrm{AUDIORATIO}} \ln \frac{w_j}{\mathrm{AUDIORATIO}}, \\
\mathbf{P}_{\perp} &= \mathbf{I}_d - \mathbf{U}\mathbf{U}^\top, \qquad
\mathbf{h}' = \mathbf{P}_{\perp}\mathbf{h} = \mathbf{h} - \mathbf{U}\!\left(\mathbf{U}^\top\mathbf{h}\right)
\end{aligned} \tag{8-3}
$$

Here, $\mathcal{A}$ indexes audio key positions with attention weights $w_j$, $\mathbf{U} \in \mathbb{R}^{d \times r}$ ($\mathbf{U}^\top \mathbf{U} = \mathbf{I}_r$) holds orthonormal hallucination basis vectors extracted offline via SVD on pure silence/noise, and $\mathbf{h}$ is an intermediate decoder hidden state. During real speech, `AUDIORATIO` stays high with low entropy; during ungrounded silence, `AUDIORATIO` drops below `0.12` while entropy nears `1.0`. Geometrically, if horizontal axis $\mathbf{u} = (1, 0)^\top$ marks hallucination and the vertical axis marks speech, projecting $\mathbf{h} = (3, 4)^\top$ subtracts $(3, 0)^\top$ to yield $\mathbf{h}' = \mathbf{(0, 4)^\top}$—zeroing hallucination while leaving true speech untouched.

![Figure 8-4 Streaming partial-result stabilizer flicker-vs-lag trade-off and noisy ASR temperature calibration curve](../figures_en/fig28_ch05_post_asr_stabilizer.png)

*Figure 8-4 shows on the left that a `W=4, k=2` stabilizer cuts caption flicker from `24.3%` down to `3.0%` for just `50 ms` extra lag, and on the right that uncalibrated noisy ASR is heavily overconfident (`ECE = 0.110`), dropping `13×` to `0.008` after temperature scaling.*

**3. Longest Common Prefix (LCP) Anti-Flicker Stabilizer.** Pushing raw sliding-window hypotheses straight to UI causes jarring back-and-forth word flips. Production captions maintain a strictly monotonic **committed prefix $\mathbf{c}_t$** ($\mathbf{c}_{t-1} \preceq \mathbf{p}$) plus a live preview tail via **LocalAgreement-$n$ / sliding-window majority voting**:

$$
\mathbf{c}_t = \arg\max_{\mathbf{p} \in \mathcal{C}_t,\; \mathbf{c}_{t-1} \preceq \mathbf{p}} \lvert \mathbf{p} \rvert, \qquad
\mathcal{C}_t = \left\{\mathbf{c}_{t-1}\right\} \cup \left\{\mathbf{s} : \mathrm{cnt}_W(\mathbf{s}) \ge m_{\mathrm{vote}}\right\} \cup \left\{\mathrm{LCP}(\mathcal{Q}_t) : \lvert \mathcal{Q}_t \rvert = W\right\} \tag{8-4}
$$

Here, $\mathcal{Q}_t$ stores the last $W$ hypotheses, $m_{\mathrm{vote}}$ is the early-commit vote threshold, and $\mathrm{LCP}(\mathcal{Q}_t)$ is the longest common prefix across $\mathcal{Q}_t$ (snapped back to the last word boundary in space-delimited scripts). Tracing 5 steps under $W = m_{\mathrm{vote}} = 2$ (`LocalAgreement-2`) on Mandarin `"jin-tian tian-qi bu..."` (*"today's weather is not..."*) shows how step 3's acoustic glitch (`"tian-qi"` -> `"sweet-air"`) never rolls back committed text:

| Step $t$ | Raw Streaming Hypothesis | Window Queue $\mathcal{Q}_t$ ($W=2$) | Common Prefix $\mathrm{LCP}$ | Committed $\mathbf{c}_t$ (Monotonic) | UI Preview Tail |
|---|---|---|---|---|---|
| $t=1$ | `today` | `[today]` (not full) | — | `""` | `today` |
| $t=2$ | `today wea` | `[today, today wea]` | `today` | **`today`** (first commit) | `wea` |
| $t=3$ | `today sweet` (glitch) | `[today wea, today sweet]` | `today` | **`today`** (**zero rollback**) | `sweet` |
| $t=4$ | `today weather` (recovered) | `[today sweet, today weather]` | `today` | **`today`** | `weather` |
| $t=5$ | `today weather is` | `[today weather, today weather is]` | `today weather` | **`today weather`** (safe advance) | `is` |

![Figure 8-5 Closed-loop streaming subtitle pipeline uniting 2D lattice decoding, 4-frame LCP stabilization, reduplication cleanup, and three-rule endpointing](../figures_en/fig105_concept_rnnt_lattice_stabilizer.png)

*Figure 8-5 connects lattice decoding on the left to LCP stabilization, whitelist reduplication cleanup, and Chapter 6 Equation `(6-11)` three-rule endpointing on the right.*

**4. DF-ASR Semantic-Aware ITN, Stutter Cleanup, and Strict Stage Ordering.** Post-ASR Inverse Text Normalization (ITN) converts spoken numbers to written forms, yet naive regex rules routinely misfire. In Mandarin, they turn approximate phrases like *"san-wu-ge ren"* (*"three to five people"*) into *"35 people,"* idioms like *"yi-xin yi-yi"* (*"wholeheartedly"*) into *"1-heart 1-mind,"* or *"wan-yi"* (*"just in case"*) into *"10001."* **DF-ASR Semantic-Aware ITN** (`arXiv:2609.02901`) runs lightweight semantic classification first. It separates `REQUIRE-ITN` spans (currency, dates, versions, phone numbers: *"fifty thousand three hundred yuan"* -> `"50,300 yuan"`) from `FORBID-ITN` spans (approximations, idioms, fixed expressions).

Next comes **streaming stutter cleanup**, collapsing accidental encoder stutters (`"I I I went"`) while whitelisting natural reduplications (`SAFE_REDUPLICATION_CHARS`, e.g., Mandarin *"mama"*, *"xie-xie"*, capped at 2 repetitions). These four post-ASR stages must run in one **non-negotiable order**: **(1) LCP prefix locking -> (2) stutter cleanup -> (3) punctuation restoration -> (4) DF-ASR semantic ITN**. Running ITN before LCP turns an uncommitted preview `"one thousand"` into `"1000"` and then clashes character-by-character when `"one thousand fifty"` arrives, triggering severe flicker; running stutter cleanup after ITN accidentally deletes legitimate repeated digits like `"8888"` inside phone numbers.

**5. Confidence Temperature Calibration (Protecting Downstream Tool Calls).** As Figure 8-4 (right) shows, raw noisy ASR is dangerously overconfident (`ECE = 0.110`), reporting `0.95` confidence even on misheard amounts or names. Any Voice Agent using ASR confidence to choose between executing an action and asking for confirmation should fit a single scalar temperature $T_{\mathrm{temp}} > 1$ on noisy validation data:

$$
\hat{p}_{\mathrm{cal}}(v \mid \mathbf{z}) = \frac{\exp\!\left(z_v / T_{\mathrm{temp}}\right)}{\sum_{k \in \mathcal{V}} \exp\!\left(z_k / T_{\mathrm{temp}}\right)} \tag{8-5}
$$

Here, $\mathbf{z}$ is the raw decoder logit vector and $T_{\mathrm{temp}}$ minimizes negative log-likelihood on a noisy calibration set. Temperature scaling leaves `argmax` transcripts unchanged while driving `ECE` down to `~0.008`, making low-confidence confirmation gates trustworthy.

**6. Intra-Sentence Code-Switching, BPE Fertility, and Mixed Error Rate (`MER`).** Mandarin-English mixing (e.g., *"Let's sync on this PR tomorrow"*, modeled in open corpus `ASCEND`, `arXiv:2112.06223`) faces two structural traps: BPE **fertility $\Phi_L$** (subwords per word) inflates on low-resource or foreign words and squeezes the audio-to-text length ratio, while monolingual language priors bend embedded English words into local homophones. Four quantitative formulas diagnose and correct both effects:

$$
\begin{aligned}
\rho_{\mathrm{a/t}}(L) &= \frac{f_r}{r_w\,\Phi_L}, \qquad
\mathrm{CMI} = 100 \times \left(1 - \frac{\max_{l} w_l}{N_{\mathrm{tot}} - u_{\mathrm{ind}}}\right), \\
s_{\mathrm{LAL}}(y_u) &= \ln P_{\mathrm{ac}}(y_u \mid \mathbf{X}) + \gamma \ln P_{\mathrm{LM}}\!\bigl(y_u \mid \mathbf{y}_{<u},\; \hat{l}_{t(u)}\bigr), \qquad
\mathrm{MER} = \frac{N_{S,\mathrm{zh+en}} + N_{D,\mathrm{zh+en}} + N_{I,\mathrm{zh+en}}}{N_{\mathrm{char,zh}} + N_{\mathrm{word,en}}}
\end{aligned} \tag{8-6}
$$

Here, $f_r$ is acoustic frame rate, $r_w$ is speaking rate (words/s), $w_l$ is word count in language $l$, $N_{\mathrm{tot}}$ is total words, $u_{\mathrm{ind}}$ counts punctuation/language-independent numbers, $\hat{l}_{t(u)}$ is the frame-level LID tag at alignment step $t(u)$, and $\gamma$ weights the LM score. On a 10-word mixed sentence (`6` Mandarin, `4` English), $\mathrm{CMI} = 100(1 - 6/10) = \mathbf{40\%}$. An embedded English token like `sync` loses `-1.20` to a Mandarin homophone under a locked Chinese LM prior, then flips to **`+1.60`** once frame-level Language-Aligned LM scoring (`LAL`) activates. Always evaluate mixed Chinese-English speech with **`MER`** (Chinese per character, English per word): naive whitespace WER merges unspaced Chinese text into giant blobs, inflating a true `22.2%` error rate to a bogus `60.0%`.

![Figure 8-6 Cross-lingual BPE fertility compression of audio-to-text ratio and LAL margin flip on embedded English tokens](../figures_en/fig80b_ch18_codeswitch_bpe_lal.png)

*Figure 8-6 quantifies how BPE fertility squeezes the 12.5 Hz audio-to-text ratio on the left, and shows on the right how frame-level LAL scoring flips embedded English margins from negative to positive.*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim12_wer_cer_mer_diff.html?embed=1&amp;lang=en" data-sim-title="Sim-12 True-Kernel Evaluator: WER / CER / MER Tokenization Differences and Punctuation/ITN Traps">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-12 True-Kernel Evaluator — WER / CER / MER Splits and Punctuation/ITN Traps
      <span class="sim-embed-sub">On-demand load · Compare inflated whitespace WER on code-switched text, unified MER scoring, and the 0% WER payment-reversal counterexample</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-8-3"></a>

## 8.3 Diagnostic Casebook of 14 Production ASR Failure Modes

When live ASR degrades, guessing bigger beam sizes or kicking off full retraining wastes weeks. Effective triage works like clinical diagnosis: classify the failure into one of five families—**acoustic front-end, silence hallucination, long-audio streaming, code-switching/ITN/hotwords, and accents/overlap**—then apply targeted remedies verified by telemetry and audio listening.

![Figure 8-7 End-to-end production ASR engineering pipeline marking all 14 failure interception checkpoints](../figures_en/svg/svg_v3_v1_09_asr_engineering_pipeline.svg)

*Figure 8-7 traces live audio from resampling and VAD gating through chunked encoding, hotword biasing, and post-ASR ITN, pinpointing where each of the 14 failure modes is intercepted.*

<a name="sec-8-3-1"></a>

### 8.3.1 Listening Workbench: 12 Shared-Gain Hard-Case Audio Clips

Before walking through the 14 cases, put on headphones (lower volume first) and listen to the **12 real-world stress clips** below (`group_id = rb_t1`, unified export gain `0.836235`, `48 kHz` mono Opus). Because all 12 clips share one exact gain reference, you can hear reverberation tails, cafe babble, and narrowband telephone filtering directly without loudness illusions:

| Audio Clip Link | Duration | Real Acoustic Stress Condition | Linked Diagnostic Focus |
|---|---:|---|---|
| [rb_t1_01.ogg](../assets/audio/real_bench/part1/rb_t1_01.ogg) | `5.13 s` | Clean English digits and reading baseline (LibriSpeech dev-clean, CC-BY-4.0) | Reference baseline and ITN digit formatting |
| [rb_t1_02.ogg](../assets/audio/real_bench/part1/rb_t1_02.ogg) | `5.85 s` | Mandarin-English intra-sentence code-switching (Public Domain Mark 1.0) | Case 10: Homophone corruption and MER splitting |
| [rb_t1_03.ogg](../assets/audio/real_bench/part1/rb_t1_03.ogg) | `5.86 s` | Fast English connected speech and reductions (LibriSpeech dev-clean, CC-BY-4.0) | Case 13: Weak-form word drops in small CTC models |
| [rb_t1_04.ogg](../assets/audio/real_bench/part1/rb_t1_04.ogg) | `3.51 s` | Rapid dense syllable stream (`1.18×` WSOLA speedup, PDM 1.0) | Case 8: Low-rate models hitting $U \le T$ frame scarcity |
| [rb_t1_05.ogg](../assets/audio/real_bench/part1/rb_t1_05.ogg) | `4.59 s` | Slow speech with stretched vowels and pauses (PDM 1.0) | Case 6: Aggressive endpointing slicing mid-sentence |
| [rb_t1_06.ogg](../assets/audio/real_bench/part1/rb_t1_06.ogg) | `4.42 s` | Moderate room reverberation ($RT_{60} = 0.65\ \mathrm{s}$, PDM 1.0) | Case 2: Short-lookahead streaming WER degradation |
| [rb_t1_07.ogg](../assets/audio/real_bench/part1/rb_t1_07.ogg) | `4.72 s` | Heavy far-field hall reverberation ($RT_{60} = 1.25\ \mathrm{s}$, PDM 1.0) | Case 2: Consonant smearing and extended VAD tails |
| [rb_t1_08.ogg](../assets/audio/real_bench/part1/rb_t1_08.ogg) | `3.77 s` | Steady broadband rain background ($\mathrm{SNR} = +10\ \mathrm{dB}$, PDM 1.0) | Case 4: Un-gated AED hallucination on steady noise |
| [rb_t1_09.ogg](../assets/audio/real_bench/part1/rb_t1_09.ogg) | `4.20 s` | Multi-talker cafe babble ($\mathrm{SNR} = +5\ \mathrm{dB}$, PDM 1.0) | Case 14: Background talker bleed and VAD false triggers |
| [rb_t1_10.ogg](../assets/audio/real_bench/part1/rb_t1_10.ogg) | `3.77 s` | Sudden mechanical keyboard and applause impulses ($\mathrm{SNR} = +4\ \mathrm{dB}$, PDM 1.0) | Case 3: Transient broadband spikes inserting spurious words |
| [rb_t1_11.ogg](../assets/audio/real_bench/part1/rb_t1_11.ogg) | `4.20 s` | Severe composite noise ($\mathrm{SNR} = 0\ \mathrm{dB}$, PDM 1.0) | Cases 3 and 5: Aggressive denoising artifacts hurting WER |
| [rb_t1_12.ogg](../assets/audio/real_bench/part1/rb_t1_12.ogg) | `3.47 s` | Narrowband telephony (`300–3,400 Hz` + $\mu$-law companding, PDM 1.0) | Case 1: Lost fricatives `/s, f, sh/` and sample-rate mismatch |

When ingesting multi-track meeting or broadcast audio into ASR, never collapse stereo channels into mono blindly before checking track layout. Put on headphones and audition [rb_add_06_01.ogg](../assets/audio/real_bench/part1/rb_add_06_01.ogg) (`6.01 s`, `48 kHz` stereo Opus from group `rb_add_06`, shared export gain `0.968135`, CC0-1.0): for the first `3.0 s`, left-channel speech stays cleanly separated from right-channel piano, whereas collapsing to mono at `3.0 s` buries speech under accompaniment—showing why production pipelines should transcribe per channel instead of averaging blindly.

<a name="sec-8-3-2"></a>

### 8.3.2 Five Failure Families · 14 Production Diagnostic Cases

**Family 1: Acoustic Front-End and Channel Degradation (Cases 1–3)**

- **Case 1 · Silent Sample-Rate Mismatch and Narrowband Cutoff** ([`rb_t1_12.ogg`](../assets/audio/real_bench/part1/rb_t1_12.ogg)): Feeding `8 kHz` telephony or `48 kHz` meeting audio straight into a `16 kHz` model stretches or squeezes the spectrum into gibberish; even after proper resampling, `300–3,400 Hz` telephony strips voiceless fricatives `/s, f, sh/`. **Fix**: Enforce polyphase anti-aliased resampling to `16 kHz` at ingestion and fine-tune telephony models with narrowband and $\mu$-law augmentation.
- **Case 2 · Far-Field Reverberation Smearing Consonants** ([`rb_t1_06.ogg`](../assets/audio/real_bench/part1/rb_t1_06.ogg), [`rb_t1_07.ogg`](../assets/audio/real_bench/part1/rb_t1_07.ogg)): Once $RT_{60} \ge 0.8\ \mathrm{s}$, vowel energy tails bury following plosives and spike CER on tiny `160 ms` streaming chunks. **Fix**: Relax streaming lookahead into the `480 ms` sweet spot (Figure 8-8) and place array beamforming plus dereverberation ahead of ASR on multi-mic hardware.
- **Case 3 · Impulsive Transients and Over-Denoising Artifacts** ([`rb_t1_10.ogg`](../assets/audio/real_bench/part1/rb_t1_10.ogg), [`rb_t1_11.ogg`](../assets/audio/real_bench/part1/rb_t1_11.ogg)): Aggressive single-channel denoisers tuned for human listening often shave off voiceless consonants and add musical noise—raising perceived cleanliness while **worsening ASR WER**. **Fix**: Always validate front-end denoisers by downstream WER, blend `15%–25%` dry residual signal at low SNR, or rely on noise-pretrained multi-domain ASR backbones.

![Figure 8-8 Streaming chunk lookahead vs far-field meeting WER trade-off and TDT frame-skipping step savings](../figures_en/fig27_ch05_rnnt_streaming_latency.png)

*Figure 8-8 (left) confirms Case 2's physics: far-field meetings are far more sensitive to lookahead than clean reading, and widening chunks from `160 ms` to `480 ms` recovers nearly half the streaming accuracy gap.*

**Family 2: Silence Hallucination and Endpoint Drift (Cases 4–6)**

- **Case 4 · Autoregressive Looping on Long Silence or Steady Noise** ([`rb_t1_08.ogg`](../assets/audio/real_bench/part1/rb_t1_08.ogg)): Across `> 10 s` of silence or rain, `AUDIORATIO` falls below `0.2` and AED/LLM decoders drift into text completion, emitting phantom subtitles or loops. **Fix**: Gate silence with `FireRedVAD` or `Silero VAD`, enforce compression-ratio fallback (Eq. `7-2`), disable `condition_on_previous_text` over noise, and add Equation `(8-3)` subspace projection on sensitive lines.
- **Case 5 · Instrumental Music Triggering Phantom Lyrics**: Energy VADs mistake loud BGM or reverberant vocals for speech, causing recognizers to fabricate unrelated phrases. **Fix**: Use event-aware neural VADs (`FireRedVAD` separating speech from music/singing), drop pure music, and route true singing to singing-trained `Qwen3-ASR`.
- **Case 6 · Over-Tight Endpointing Slicing Slow Speech** ([`rb_t1_05.ogg`](../assets/audio/real_bench/part1/rb_t1_05.ogg)): Setting end-of-speech silence below `300 ms` cuts speakers mid-breath into broken fragments. **Fix**: Deploy Chapter 6 Equation `(6-11)` three-rule endpointing with `450–650 ms` trailing silence plus lightweight semantic completeness checks before triggering downstream LLM replies.

**Family 3: Long-Audio Truncation and Streaming Drift (Cases 7–9)**

- **Case 7 · 30 s Window-Edge Word Slicing and 448-Token Cutoff**: Fixed-window Whisper models slice cross-boundary words on hard `seek` advances and drop trailing seconds whenever dense speech hits `max_target_positions = 448`. **Fix**: Pre-slice offline audio along VAD pauses into `15–25 s` logical chunks, or switch to `20 min–1 h` models (`Qwen3-ASR`, `Parakeet-TDT`).
- **Case 8 · Fast Speech Hitting Low-Rate CTC/TDT Frame Ceilings** ([`rb_t1_04.ogg`](../assets/audio/real_bench/part1/rb_t1_04.ogg)): At `>= 1.18×` speech rate, `12.5 Hz` encoders paired with tiny character sets approach `1` frame per symbol and drop characters under $U \le T$. **Fix**: Pair low-rate CTC with large BPE vocabularies (`16,384` in `Granite TurboCTC`) and give TDT ample `max_symbols_per_step` headroom (`8–10`).
- **Case 9 · Caption Flicker and Strict Prefix Deadlock**: Unstabilized streaming jumps frantically on screen, while overly rigid exact-prefix locks stall permanently if a sliding window edits one earlier comma. **Fix**: Combine Equation `(8-4)` `LocalAgreement-2` or 4-frame majority voting with fuzzy suffix re-anchoring (chunked streaming references include `CUSIDE` `2203.16758`, `SpeechLLM-XL` `2410.03752`, and `NIM4-ASR` `2604.18105`).

**Family 4: Code-Switching, Numbers, and Proper Nouns (Cases 10–12)**

- **Case 10 · Homophone Swallowing on Code-Switching** ([`rb_t1_02.ogg`](../assets/audio/real_bench/part1/rb_t1_02.ogg)): Monolingual priors rewrite embedded acronyms (`PR`, `sync`, `GPU`) into phonetic lookalikes while whitespace WER masks true accuracy. **Fix**: Use shared multilingual backbones with Equation `(8-6)` frame-level `LAL` scoring and evaluate strictly with **`MER`**.
- **Case 11 · Regex ITN and Missing-Comma Meaning Reversals** ([`17_hotword_bias_ctm_diff.txt`](../assets/annotations/specimens/17_hotword_bias_ctm_diff.txt) Case C): Regex ITN turns *"three to five people"* into *"35 people,"* and dropping one comma flips a payment confirmation while normalized WER still reports `0.00%`. **Fix**: Enforce `DF-ASR` dual-class ITN (`REQUIRE-ITN` vs `FORBID-ITN`) and dual normalized + orthographic WER/CER release gates.
- **Case 12 · Aggressive Hotword Biasing Hijacking Ordinary Words** ([`17_hotword_bias_ctm_diff.txt`](../assets/annotations/specimens/17_hotword_bias_ctm_diff.txt) Case B): Blind shallow fusion turns `"zhang-zui"` (*"open mouth"*) into `"Zhang Wei"`. **Fix**: Switch to `G14` TCPGen with `<OOB>` escape (Eq. `8-2`) or retrieval-scoped Top-$K$ lists, always gating releases on both recall and false-biasing sets.

**Family 5: Heavy Accents and Multi-Talker Overlap (Cases 13–14)**

- **Case 13 · Heavy Accents, Dialects, and English Connected Reductions** ([`rb_t1_03.ogg`](../assets/audio/real_bench/part1/rb_t1_03.ogg)): Small non-autoregressive models lack contextual inference and drop reduced forms (`"going to"` -> `"gonna"`) or shifted dialect tones. **Fix**: Route accented and dialect workloads to `FireRedASR2S` or `Qwen3-ASR-1.7B` with light domain LoRA adaptation.
- **Case 14 · Multi-Talker Babble and Barge-In Bleed** ([`rb_t1_09.ogg`](../assets/audio/real_bench/part1/rb_t1_09.ogg), [`05_stm_ctm_eval.txt`](../assets/annotations/specimens/05_stm_ctm_eval.txt)): Background chatter shares human speech spectra, fooling standard VAD and denoisers while crashing word confidence below `0.45` during overlap. **Fix**: Use diarization plus SOT for multi-speaker meeting logs, or place voiceprint PSE / lip-guided AV-TSE with silence gating ahead of ASR on single-user devices.

<a name="sec-8-3-3"></a>

### 8.3.3 Five-Minute On-Call Triage Quick Index

When an alert fires in production, check waveform metrics before touching model weights:

| Live Production Symptom | First Two Metrics to Check | Minute-Level Mitigation | Architectural Root Fix |
|---|---|---|---|
| **Bulk gibberish or lost fricatives** | True waveform sample rate / energy above `4 kHz` | Enforce polyphase resampling to `16 kHz` at entry | Fine-tune with narrowband and $\mu$-law augmentation |
| **Phantom ads or loops in silence** | `AUDIORATIO` / `zlib` ratio and VAD speech share | Enable `FireRedVAD` skipping + disable noise conditioning | Deploy Eq. `(8-3)` subspace projection or switch to TDT/CTC |
| **Flickering captions or stuck stream** | Partial edit rate / `raw_prefix` miss count | Switch to `LocalAgreement-2` + fuzzy suffix re-anchoring | Move to `480 ms` block-causal encoder or `Voxtral-Realtime` |
| **Missed entities or hijacked words** | Hotword recall / near-homophone `False Biasing Rate` | Lower fusion weight and cap static list `< 200` terms | Upgrade to `<OOB>`-guarded `G14` TCPGen |
| **Broken financial semantics at low WER** | Orthographic CER / punctuation F1 / calibrated `ECE` | Enable `FORBID-ITN` protect list + temperature scaling | Ship `DF-ASR` dual-class ITN and dual WER/CER gates |

---

<a name="sec-8-4"></a>

## 8.4 Simultaneous Speech Translation (SimulST) and Isochronous Dubbing

Translating incoming speech into target-language captions (S2TT) or target speech (S2ST) while the speaker is still mid-sentence is **Simultaneous Speech Translation (SimulST)**. It raises streaming difficulty by another order of magnitude: ASR aligns monotonically along time, whereas cross-lingual translation must cross **syntactic reordering**, most famously translating **SOV (Subject-Object-Verb)** languages like German, Japanese, and Korean into **SVO (Subject-Verb-Object)** languages like English or Mandarin.

![Figure 8-9 German SOV to Mandarin SVO simultaneous translation reordering walkthrough and latency control loop](../figures_en/svg/svg_v3_v1_10_simulst_reorder_walkthrough.svg)

*Figure 8-9 contrasts fixed Wait-$k$ against adaptive read/write policies on a verb-final clause, alongside the timeline compression from three-stage cascades to multi-stream SimulST.*

<a name="sec-8-4-1"></a>

### 8.4.1 Cascade Latency, Wait-$k$, and Closing the `LAAL` Length-Cheating Loophole

Classic `ASR -> MT -> TTS` cascades add three wait stages serially (`3–5 s` total lag), lock upstream ASR homophone errors permanently, and erase the speaker's original voice timbre and emotion at the text boundary. Modern end-to-end SimulST pursues two direct routes: discrete-unit monotonic speech translation (`SeamlessStreaming`) and unified multi-stream Transformers advancing source audio, inner-monologue text, and offset target audio on one clock (`Hibiki`):

```text
3-Stage Cascade:
  [=== Wait Full ASR (1.5 s) ===]--▶[MT (0.8 s)]--▶[TTS Start (0.9 s)]   3-5 s lag, timbre lost
Multi-Stream SimulST:
  Source Audio  [a1][a2][a3][a4][a5]... (80 ms/step, continuous ingest)
  Target Text      [t1][t2][t3][t4]...  (live inner-monologue translation)
  Target Audio         [y1][y2][y3]...  (2-frame = 160 ms offset, timbre preserved)
```

Every SimulST decoder executes a binary loop at each step: **listen to one more source chunk (`READ`)** or **emit the next target token (`WRITE`)**. The classic fixed policy is **Wait-$k$** (`arXiv:1810.08398`), which reads $k$ initial chunks and then alternates one write per read until the utterance ends.

Measuring how many seconds a system trails the speaker began with **Average Lagging (AL)**: average the gap between real emission time $d(t)$ and an ideal constant-rate interpreter $(t-1)/\gamma$, truncated at $t_{\mathrm{cut}}(\lvert \mathbf{X} \rvert)$ when the full source is first consumed. However, classic `AL` suffers a two-sided **length-cheating loophole**. Using hypothesis slope $\gamma_{\mathrm{hyp}} = \lvert \mathbf{y} \rvert / \lvert \mathbf{X} \rvert$ lets overly short outputs score negative lag, whereas using reference slope $\gamma_{\mathrm{ref}} = \lvert \mathbf{y}^* \rvert / \lvert \mathbf{X} \rvert$ lets verbose over-generation score absurd negative lag. **Length-Adaptive Average Lagging (LAAL, `arXiv:2206.05807`)** closes both holes in one line by setting slope $\gamma^*$ from the **maximum** of hypothesis and reference lengths:

$$
\begin{aligned}
g_{\mathrm{wait}\text{-}k}(t) &= \min\!\left(t + k - 1,\; \lvert \mathbf{X} \rvert\right), \qquad
P(\mathbf{y} \mid \mathbf{X}) = \prod_{t=1}^{\lvert \mathbf{y} \rvert} P\!\left(y_t \;\middle|\; \mathbf{y}_{<t},\, \mathbf{x}_{\le g(t)}\right), \\
\gamma^* &= \frac{\max\!\left(\lvert \mathbf{y} \rvert,\, \lvert \mathbf{y}^* \rvert\right)}{\lvert \mathbf{X} \rvert}, \qquad
\mathrm{LAAL}(\mathbf{X}, \mathbf{y}, \mathbf{y}^*) = \frac{1}{t_{\mathrm{cut}}(\lvert \mathbf{X} \rvert)} \sum_{t=1}^{t_{\mathrm{cut}}(\lvert \mathbf{X} \rvert)} \left( d(t) - \frac{t - 1}{\gamma^*} \right)
\end{aligned} \tag{8-7}
$$

Here, $\lvert \mathbf{X} \rvert$ is total source duration (seconds or chunks), $\lvert \mathbf{y} \rvert$ and $\lvert \mathbf{y}^* \rvert$ are hypothesis and reference lengths, $d(t)$ is source time consumed when emitting target word $t$, and $t_{\mathrm{cut}}(\lvert \mathbf{X} \rvert) = \min\{t : d(t) = \lvert \mathbf{X} \rvert\}$ is the stopping step.

**Quick Check Against Over-Generation Gaming**: Take a `10 s` source clip whose reference translation has `10` words. Suppose a speculative system blurts `1` word every `0.5 s`, over-generating `20` words by `10 s` ($d(t) = 0.5 t$, $t_{\mathrm{cut}} = 20$). Under legacy reference slope $\gamma_{\mathrm{ref}} = 10/10 = 1$ word/s, word `20` registers $10 - 19 = -9\ \mathrm{s}$, reporting a bogus **`-4.25 s`** average lag as if predicting the future! Under `LAAL`, $\gamma^* = \max(20, 10) / 10 = \mathbf{2}$ words/s, so every step honestly reports $0.5 t - 0.5(t-1) = \mathbf{+0.50\ \mathrm{s}}$, locking total lag at **`+0.50 s`**.

<a name="sec-8-4-2"></a>

### 8.4.2 Six-Step German SOV Reordering Walkthrough and Adaptive Policies (AlignAtt / EMMA)

Split a German perfect-tense sentence into six speech chunks: `"Ich | gestern | im Café | einen Kaffee | getrunken | habe"` (literally *"I | yesterday | in-the cafe | a coffee | drunk | have"*). The main verb `getrunken` arrives only in chunk 5, yet natural SVO translation needs the verb right before `"a coffee"`. Comparing fixed `Wait-1` against adaptive policies (`AlignAtt` / `EMMA`) step by step exposes why fixed $k$ breaks down:

| Step | New German Chunk (SOV) | Fixed Wait-1 Action and SVO Output | AlignAtt / EMMA Adaptive Action and Output | Quality and Lag Consequence |
|---|---|---|---|---|
| 1 | `Ich` | `WRITE` -> `I` (emits immediately after 1 chunk) | `READ` (cross-attention hugs edge; wait) | Wait-1 jumps ahead; adaptive waits 1 chunk |
| 2 | `gestern` | `WRITE` -> `Yesterday I` | `WRITE` -> `Yesterday I` (subject and time settled) | Both policies even |
| 3 | `im Café` | `WRITE` -> `Yesterday at the cafe I` | `WRITE` -> `Yesterday at the cafe I` (location settled) | Both policies even |
| 4 | `einen Kaffee` | `WRITE` -> `... **bought**` (only 4 chunks seen — **wrong verb guessed!**) | **`READ` (dynamic wait)** (object seen, but verb slot still attends to edge) | **Wait-1 permanently commits a fatal mistranslation** |
| 5 | `getrunken` | `WRITE` -> `... a coffee` (cannot retract `"bought"`) | `WRITE` -> `... **drank a coffee**` (emits immediately once verb arrives) | **Adaptive neatly clears the verb blind spot** |
| 6 | `habe` | `WRITE` -> period (core verb stays wrong) | `WRITE` -> period (exact meaning preserved) | One extra wait chunk saves full semantic accuracy |

Two leading mathematical designs enable this adaptive behavior:
- **`AlignAtt` (`arXiv:2305.11408`)**: Requires zero retraining. Given an offline AED decoder over $J$ read source frames, check the peak cross-attention frame $j^*$. Whenever the peak sits safely inside the buffer ($J - j^* \ge f$), the model no longer depends on unheard future audio and executes `WRITE`; otherwise it continues `READ`.
- **`EMMA` (Efficient Monotonic Multihead Attention, `arXiv:2312.04515`, engine inside `SeamlessStreaming`)**: Replaces discrete sampling during training with a clean differentiable recursion free of early MMA `0/0` singularities, tracking attention arrival probability $q_{i,j}$ and final alignment weight $\alpha_{i,j}$ from step selection probability $p_{i,j}$:

$$
\begin{aligned}
\alpha_{0,1} &= 1, \qquad \alpha_{0,j} = 0\quad (j \ge 2), \\
q_{i,1} &= \alpha_{i-1, 1}, \qquad
q_{i,j} = \left(1 - p_{i, j-1}\right) q_{i, j-1} + \alpha_{i-1, j}\quad (j \ge 2), \qquad
\alpha_{i,j} = p_{i,j}\, q_{i,j}
\end{aligned} \tag{8-8}
$$

Here, $i$ indexes target tokens, $j$ indexes source acoustic frames, $p_{i,j} \in (0, 1)$ is the probability of stopping at frame $j$ to emit token $i$, and $q_{i,j}$ sums mass sliding rightward past frame $j-1$ plus mass stepping down from token $i-1$ at the same column $j$.

![Figure 8-10 Legacy AL length-gaming loopholes vs LAAL fix and adaptive monotonic read/write quality-latency frontier](../figures_en/fig29_ch05_s2st_waitk_lagging.png)

*Figure 8-10 (left) shows short outputs and over-generation breaking legacy `AL` into negative lag while `LAAL` stays honest; the right panel shows adaptive policies gaining clear translation quality at matched `1.5 s` lag.*

<a name="sec-8-4-3"></a>

### 8.4.3 Active SimulST Pillars, Evaluation Standards, and Isochronous Dubbing

When evaluating active SimulST systems, strictly distinguish native speech output from text-only streaming requiring external TTS, and audit weight licenses carefully:

1. **`SeamlessM4T v2` and `SeamlessStreaming` (Meta, `arXiv:2308.11596`, `arXiv:2312.05187`, `CC-BY-NC-4.0` weights)**: `SeamlessM4T v2` upgrades near-100-language S2ST and S2TT with the non-autoregressive `UnitY2` text-to-unit decoder, and `SeamlessStreaming` embeds Equation `(8-8)` **EMMA** for `~2 s`-lag multilingual simultaneous translation (sibling `SeamlessExpressive` preserves prosody and voice under a gated non-commercial license). Compliance check: while code is MIT, **pretrained weights carry `CC-BY-NC-4.0`**, so commercial deployment requires separate licensing or a permissive base.

![Figure 8-11 SeamlessM4T v2 and SeamlessStreaming unified multilingual architecture with EMMA streaming pipeline (PF-104)](../figures/papers/tier1/PF-104.png)

*Figure 8-11 from Meta AI (arXiv:2312.05187, CC BY 4.0, PF-104) depicts how Seamless integrates multilingual encoding, EMMA adaptive read/write control, and non-autoregressive discrete-unit synthesis.*

2. **`Hibiki` and `Hibiki-Zero` (Kyutai Labs, `arXiv:2502.03382`, `arXiv:2602.11072`, Apache-2.0 code / CC-BY-4.0 weights)**: Drops external cascades by reusing `Moshi`'s `12.5 Hz` (`80 ms/step`) multi-stream delayed backbone with the `Mimi` codec. Source speech and target inner-monologue text advance together while target acoustic codebooks trail by just `2` frames (`160 ms`), preserving original speaker timbre natively. `Hibiki-Zero` further removes dependence on huge aligned bilingual speech corpora, lowering barriers for lower-resource pairs (for closed-source high-fidelity multi-stream reference, see `Seed-LiveInterpret 2.0` in Further Reading).
3. **`Tencent Hy-SimulMT-30B-A3B [Text Output + External TTS]` (`Tencent-Hunyuan/Hy-SimulMT`, Apache-2.0)**: Uses a `30B`-total, `3B`-active sparse MoE LLM for direct streaming speech translation, achieving strong semantic fidelity around **`3 s` `StreamLAAL`** on RealSI long-speech benchmarks. Keep its output boundary explicit: **the model outputs streaming target text and requires an external low-latency streaming TTS for voice playback**, granting flexible brand-voice mounting at the cost of adding TTS first-packet latency to end-to-end speech lag.

Checking three reordering and code-switching cues inside [`08_simul_st_subtitles.vtt`](../assets/annotations/specimens/08_simul_st_subtitles.vtt) shows the exact telemetry fields live SimulST logs should capture (Japanese and Mandarin lines are romanized below; see the file for original scripts):

```text
00:00:06.450 --> 00:00:08.340 align:start position:10%
[SRC | ja->en SOV_reordering, read_idx=21..26] Kare wa ashita Tokyo e shuppatsu suru yotei desu.
[TGT | emit_ms=7920, lag_ms=1470] He plans to depart for Tokyo tomorrow.

00:00:08.600 --> 00:00:11.420 align:start position:10%
[SRC | de->en verb_final, read_idx=27..35] Weil der Konferenzraum stark nachhallt, muessen wir das Richtmikrofon einschalten.
[TGT | emit_ms=10890, lag_ms=2290] Because the conference room reverberates strongly, we must switch on the directional microphone.

00:00:11.800 --> 00:00:14.250 align:start position:10%
[SRC | zh-en code_switching, read_idx=36..42] Wo gang-gang kai-shi record zhe-duan benchmark ce-shi, qing que-ren yi-xia sample rate.
[TGT | emit_ms=13580, lag_ms=1780] I just started recording this benchmark test; please verify the sample rate.
```

Two field rules govern subtitle logging. First, WebVTT separates milliseconds with a **period** (`00:00:01.280`), whereas `.srt` uses a comma (`00:00:01,280`) plus numeric cue IDs; mixing them silently drops tracks in players. Second, compute `AL / LAAL` strictly from per-token `emit_ms` and `read_src_idx`, never offline cue end times—explaining why German verb-final clauses legitimately rise to `2,290 ms` lag while short Japanese clauses settle at `1,470 ms`.

Standardized simultaneous quality-latency benchmarks run inside **`SimulEval`** (`arXiv:2007.16193`), drawing multilingual S2TT sets from **`CoVoST 2`** (`arXiv:2007.10310`) and S2ST pairs from `CVSS` (listed in Further Reading).

For 100-language long-tail evaluations, teams use **FLEURS** (`arXiv:2205.12446`) and its restored-acoustics edition **`FLEURS-R`** (`arXiv:2408.06227`). Every reported score should bundle `SacreBLEU` with explicit tokenizer (`zh` or `ja-mecab`), reference-free semantic similarity `BLASER 2.0`, and `LAAL`.

**Isochronous Dubbing and Cross-Lingual Timbre Fidelity.** In film localization and multilingual video dubbing, accurate translation is not enough: translated speech duration must lock onto the on-screen speaker's mouth movement under **isochrony** (`arXiv:2112.08548`, `arXiv:2112.08682`):

$$
\rho_{\mathrm{iso}} = \frac{D_{\mathrm{tgt}}}{D_{\mathrm{src}}} \in [0.90,\; 1.10] \tag{8-9}
$$

Here, $D_{\mathrm{src}}$ is the original spoken span and $D_{\mathrm{tgt}}$ is synthesized dubbed duration. Holding `[0.90, 1.10]` coordinates three stages: (1) length-controlled translation matched to target syllable rate, (2) §8.1 forced alignment extracting pause slots to mirror rhythm, and (3) rate-tuned synthesis that disentangles content, prosody, and speaker timbre (e.g., `Vevo`, `arXiv:2502.07243`) to prevent foreign-accent leakage—always rating **timbre similarity** and **target-language accent naturalness** separately in blind listening tests.

| SimulST System | Output Mode and Core Mechanism | Latency Profile and Reordering | License and Typical Deployment Boundary |
|---|---|---|---|
| **`SeamlessStreaming`** | End-to-end S2ST / S2TT; UnitY2 + EMMA monotonic attention | `~2 s` lag; EMMA waits dynamically for final verbs | MIT code / **`CC-BY-NC-4.0` weights** (commercial use requires license) |
| **`Hibiki` / `Hibiki-Zero`** | End-to-end S2ST; 12.5 Hz multi-stream delay + Mimi codec | `80 ms` ticks, `160 ms` audio offset, native timbre | Apache-2.0 code / CC-BY-4.0 weights; tight lag still stresses long inversions |
| **`Hy-SimulMT-30B-A3B`** | **`[Text Output + External TTS]`**; 30B-A3B sparse MoE | `~3 s` StreamLAAL on long speech, high fidelity | Apache-2.0; voice delivery must add streaming TTS first-chunk delay |
| **Isochronous Dubbing Pipeline** | Length-controlled MT + forced-aligned pauses + disentangled TTS | Relaxes live lag to enforce $\rho_{\mathrm{iso}} \in [0.90, 1.10]$ | Built for film/course localization; grade timbre and native accent separately |

We have now closed the entire speech-recognition loop—from core algorithms (Chapter 6) and flagship architectures (Chapter 7) to forced alignment, `<OOB>` hotwords, stability layers, 14 failure modes, and simultaneous translation (Chapter 8). Vol.1 concludes next in [Chapter 9 · Speaker Intelligence, Cocktail-Party Speech Separation, and Audio-Visual Lip-Reading](09_speaker-diarization-tse-avsr.md), tackling speaker verification, diarization, target-speaker extraction, and noise-resistant **audio-visual speech recognition (AVSR)**.

---

<a name="sec-8-5"></a>

## 8.5 Practice Exercises and Thought Questions

> These exercises test `G15` forced alignment, `G14` TCPGen probability conservation, post-ASR hygiene, 14-mode failure triage, and `LAAL` evaluation. Verify your answers directly against the repository kernels and annotation specimens.

- <a id="q-e08-01"></a>**`E08-01` (`G15` CTC Viterbi Skip Ban and Silence Absorption by Hand)**: Following [`codes/kernels/g15_ctc_viterbi_forced_align.py`](../codes/kernels/g15_ctc_viterbi_forced_align.py), take 4 frames over `{0:<blank>, 1:a, 2:b}` with log-emissions `t=0: [-1, -4, -4]`, `t=1: [-4, -1, -4]`, `t=2: [-4, -1, -1]`, and `t=3: [-4, -4, -1]`. Compute by hand the optimal CTC Viterbi state path, total score, and token frame spans for `"ab"` and for `"aa"` (changing `t=3` to `[-4, -1, -4]`), explaining why plain DTW contaminates the first token with `t=0` silence.
- <a id="q-e08-02"></a>**`E08-02` (`G14` TCPGen `<OOB>` Mass-Return Conservation)**: Given base probabilities $P_{\mathrm{base}} = [0.10, 0.20, 0.70]$ over vocabulary `{0, 1, 2}`, valid trie token $\mathcal{Y}_{\mathrm{valid}} = \{1\}$, and raw gate $p_{\mathrm{ptr\_gate}} = 0.50$, compute $P_{\mathrm{gen}}$, $\tilde{P}_{\mathrm{ptr}}$, and $P_{\mathrm{final}}$—verifying exact sum `1.0`—when (1) raw pointer assigns `0.90` to token `1` and `0.10` to `<OOB>`, and (2) `<OOB>` jumps to `0.96` (`0.04` on token `1`).
- <a id="q-e08-03"></a>**`E08-03` (STM/CTM Parsing Bug and Confidence Rescoring Trigger)**: Read [`05_stm_ctm_eval.txt`](../assets/annotations/specimens/05_stm_ctm_eval.txt) to compute true end times and overlap duration (ms) for CTM entries `thousand` (`356.810, 0.310`) and `yeah` (`356.860, 0.240`). Explain how misreading CTM column 4 as an end time breaks alignment, and specify a second-pass rescoring trigger combining word confidence and overlap.
- <a id="q-e08-04"></a>**`E08-04` (Three Post-ASR Hygiene Traps)**: In a customer-service ASR stream, inspect (1) sliding hypotheses `["book tomorrow", "book tomorow after", "book tomorrow afternoon"]` (trace committed prefix and preview tail under $W=2$ LCP), (2) `"roughly three to five people coming tomorrow at ten AM"` (tag `FORBID-ITN` vs `REQUIRE-ITN` spans per DF-ASR), and (3) reference `"No, transfer fifty thousand to Zhang Wei"` vs `"Do not transfer fifty thousand to Zhang Wei"`, explaining why orthographic error rates are mandatory alongside normalized WER.
- <a id="q-e08-05"></a>**`E08-05` (Targeted 14-Mode Failure Triage)**: An enterprise deploys `Qwen3-ASR-1.7B` on `8 kHz` call-center audio and logs three alerts: (1) overall accuracy collapses with missing fricatives, (2) `15 s` hold silence produces *"Thanks for subscribing,"* and (3) adding `300` insurance terms via shallow fusion turns common word *"premium"* into a rare product name. Match each symptom to its §8.3 case number, root cause, and minimal closed-loop fix.
- <a id="q-e08-06"></a>**`E08-06` (`LAAL` Anti-Gaming Arithmetic and SOV Trade-Offs)**: An `8 s` German utterance maps to an `8`-word English reference. System A over-generates `1` word every `0.5 s` (`16` words by `8 s`); System B waits through the first `4 s` for the final verb and emits `2` words per second at `5, 6, 7, 8 s` (`8` words total). Compute both legacy reference-slope $\mathrm{AL}_{\mathrm{ref}}$ and `LAAL` for both systems, explain how `LAAL` stops System A's gaming, and contrast commercial deployment trade-offs of `SeamlessStreaming` vs `Hy-SimulMT-30B-A3B`.

---

## Further Reading and Primary References

1. **Word-Level Forced Alignment and Annotation Standards**: Pratap, V. et al. (2023), *Scaling Speech Technology to 1,000+ Languages (MMS)* (`arXiv:2305.13516`); Bain, M. et al. (2023), *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio* (`arXiv:2303.00747`); Wagner, M. et al. (2024), *CrisperWhisper: Accurate Timestamps on Verbatim Speech Transcriptions* (`arXiv:2408.16589`); Shi, X. et al. (2026), *Qwen3-ASR & Qwen3-ForcedAligner* (`arXiv:2601.21337`).
2. **Contextual Hotword Biasing and Benchmarks**: Sun, G. et al. (2021), *Tree-constrained Pointer Generator for End-to-end Contextual Speech Recognition (TCPGen)* (`arXiv:2109.00627`); ContextASR-Bench (`arXiv:2507.05727`).
3. **Streaming Endpointing, Silence Hallucination Suppression, and Post-ASR Layers**: Dong, L. & Xu, B. (2020), *CIF* (`arXiv:1905.11235`); An, K. et al. (2022), *CUSIDE* (`arXiv:2203.16758`); Seide, F. et al. (2024), *SpeechLLM-XL* (`arXiv:2410.03752`); *NIM4-ASR* (`arXiv:2604.18105`); Koenecke, A. et al. (2024), *Careless Whisper* (`arXiv:2402.08021`); *Calm-Whisper* (`arXiv:2505.12969`); *Hallucination Space Projection* (`arXiv:2609.04561`); *Dual-Form ASR (DF-ASR ITN)* (`arXiv:2609.02901`); FireRedVAD (`arXiv:2603.10420`); Lovenia, H. et al. (2022), *ASCEND* (`arXiv:2112.06223`).
4. **Simultaneous Speech Translation Policies, Metrics, and Systems**: Ma, M. et al. (2019), *STACL / Wait-$k$* (`arXiv:1810.08398`); Papi, S. et al. (2022), *Over-Generation Cannot Be Rewarded: LAAL* (`arXiv:2206.05807`); Papi, S. et al. (2023), *AlignAtt* (`arXiv:2305.11408`); Ma, X. et al. (2023), *EMMA* (`arXiv:2312.04515`); Ma, X. et al. (2020), *SimulEval* (`arXiv:2007.16193`); Wang, C. et al. (2020), *CoVoST 2* (`arXiv:2007.10310`); Jia, Y. et al. (2022), *CVSS* (`arXiv:2201.03713`); Conneau, A. et al. (2022), *FLEURS* (`arXiv:2205.12446`); *FLEURS-R* (`arXiv:2408.06227`); Meta AI (2023), *SeamlessM4T* (`arXiv:2308.11596`) & *SeamlessStreaming* (`arXiv:2312.05187`); Labiausse, T. et al. (2025/2026), *Hibiki* (`arXiv:2502.03382`) & *Hibiki-Zero* (`arXiv:2602.11072`); *Seed-LiveInterpret 2.0* (`arXiv:2507.17527`); Tencent Hunyuan, `Tencent-Hunyuan/Hy-SimulMT`.
5. **Isochronous Dubbing and Cross-Lingual Timbre Disentanglement**: Lakew, S. et al. (2021), *Isochrony-Aware NMT* (`arXiv:2112.08548`) & *Isometric MT* (`arXiv:2112.08682`); Zhang, X. et al. (2025), *Vevo* (`arXiv:2502.07243`).
