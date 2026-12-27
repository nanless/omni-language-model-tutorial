# Four stations · Change one condition at a time

[简体中文](learning-path.md) · [Orientation](../chapters_en/00_overview.md#sec-3) · [Script](../scripts/learning_path.py)

> **Link note**: Chapter links on this page point directly to source paths `../chapters_en/*.md` for GitHub and local editors; the static site stager (`scripts/stage_pages.py`) rewrites them automatically to `../site_en/*.html` when building GitHub Pages. Interactive browser-tool links append `?lang=en` so GitHub Pages (and local HTTP previews via `scripts/serve_site.py`) render in English by default; when opening a local `.html` file directly over `file://`, open the plain `.html` path and use the top-right language toggle.

An assistant has enough audio to process an order request, and a lookup has succeeded. Should it read the result aloud? Predict what happens at each station, then identify the evidence still missing. Apply the same reasoning to a birdsong recording at the last stop.

## Start here

Work at the root of the repository or the fully extracted course bundle. The script uses Python 3.10 or later (3.12+ recommended) and NumPy. Check the interpreter with the first command. If it is missing or too old, follow the [quickstart](../chapters_en/00a_quickstart.md). On Windows PowerShell, replace `.venv/bin/python` with `.venv\Scripts\python.exe`.

```bash
.venv/bin/python --version
.venv/bin/python scripts/learning_path.py --lang en --quiz
.venv/bin/python scripts/learning_path.py --lang en --quiz --variant
```

Enter A, B or C and press Return. The second round changes one condition per station. Append `--station 2` to either command to retry only the second station. Choose any number from 1 to 4. Omit `--quiz` to see the results directly. The simulation runs in memory without accessing orders, recording audio, playing sound or saving answers.

Keep three columns for each round. Write **your prediction, what the result establishes and what you still need to measure**. Read the explanations below after trying the questions.

## 1 Synthesize a vowel. When is the first group complete?

Start by converting samples to milliseconds. Run the quickstart module and compare it with the [response budget](../chapters_en/01_problem-definition.md#sec-1-4-2).

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --pool 8
```

The default two-frame group advances by 20 ms. The first window spans 25 ms and the next starts 10 ms later, so the group needs 35 ms of audio. Eight frames give an 80 ms hop and a 95 ms span. In the second round four frames give 40 and 55 ms. None of these counts include queues, computation or transport. To determine when the first packet arrives, record the reference event and packet receipt on a common clock.

**If you see 63 groups**, check the codebook. The four-frame quickstart module and `quickstart_demo` both give 63 groups. The former defaults to eight entries per stage and the latter uses four. Frame count alone cannot distinguish them.

## 2 Interrupt a lookup. What happens to a late result?

Start with [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and [interruptions](../chapters_en/09_full-duplex-dialogue.md#sec-9-2). Distinguish [playback rollback](../chapters_en/10_voice-agent-engineering.md#sec-10-3-2) from [task generations](../exercises_en/ex10_voice-agent-engineering.md#e10-11). Lower the volume before listening. Follow Part III directly in natural `Ch09 → Ch10` order: master `Ch09` turn-taking and barge-in before `Ch10` generation-id rollback, then connect online RL alignment in Part IV `Ch13 §13.3.1 DuplexPO`.

Chunks end at 300 and 500 ms. Playback stops at 350 ms. Keeping only fully acknowledged chunks retains the first one. The receipt cannot tell us whether the listener understood the first 50 ms of the next chunk. Playback is the same in both rounds. The user's request changes.

- Replacing order 42 with 99 advances the main task from generation 1 to 2. The successful response for 42 is stale.
- A read-only delivery policy query leaves the main task at generation 1. It may accept the response for 42. Speaking still depends on who holds the turn.

**If the old order plays after a stop**, check both queued speech and the callback generation. Exercise `E10-11` demonstrates the rule with flight changes. Here the old order result arrives after the new result.

## 3 Do perfect transcripts guarantee correct intent?

Review the [sarcasm example](../exercises_en/ex01_problem-definition.md#e01-11) and [paralinguistic cues](../chapters_en/07_audio-understanding-reasoning.md#sec-7-3). The two literal polarities are equally likely. Sarcasm independently flips intent. The transcript is perfect. Compare the success rates of trusting the words and reversing their polarity.

At 25% sarcasm, trusting the words gives 75% accuracy. At 50%, either rule gives 50%, with zero bits of mutual information. At 75%, reversing the words gives 75% accuracy and about 0.1887 bit. The first and last conditions share an accuracy but require opposite rules.

**If an experiment beats this bound**, check independence and look for speaker cues shared by the training and test sets. The bound depends on the stated distribution.

## 4 What can a spectral peak tell us about a field recording?

Read about [sampling](../chapters_en/00_math-foundations.md#sec-0-1-1) and [birdsong aliasing](../exercises_en/ex20_clinical-neuro-and-scientific-acoustics.md#e20-08). The chapter uses a 6200 Hz tone, which folds to 1800 Hz at 8 kHz. Here a one-second cosine at an integer frequency stands in for a bird call. The script compares the spectral peak with the folding formula under direct sampling without an anti-alias filter.

A 6412 Hz tone produces peaks at 1588 and 6412 Hz when sampled at 8 and 16 kHz respectively. At 9600 Hz both rates alias, yielding 1600 and 6400 Hz. A low-pass filter before sampling can suppress the peak. Upsampling an 8 kHz file cannot restore lost frequencies.

**If accuracy rises after changing both recorder and site**, the improvement cannot yet be attributed to bandwidth. Derive paired versions of each high-rate recording. Specify a common filtering rule and hold the species split, classifier and scoring method fixed. Compare the paired results before collecting more samples.

## Transfer the reasoning

A caller says “That was fast” and then changes the order number. How would you check the reply? Examine packet timing, playback progress, tool generation and evidence about tone separately. Measuring one does not settle the other three.

## Combining Chapter Code with the Capstone

After completing the four-station reasoning checks, follow the Edition 2.0 progressive zero-GPU hands-on ladder before moving to full capstone projects:

- **Edition 2.0 four-step hands-on ladder**: Run `.venv/bin/python scripts/omni_lab.py doctor` for a 10-second environment check → experiment with the 14 `<120`-line audible micro-toys ([`codes/toys/`](../codes/toys/README_EN.md), command `.venv/bin/python scripts/omni_lab.py toy 01..14`, including `toy13` audio sarcasm and `toy14` evaluation traps) → work through the 23 standalone exercise workbooks ([`exercises_en/`](../exercises_en/README.md), 338 CLI exercises + 12 standalone `CAP-XX` system-design capstones) alongside the 17 interactive browser tools (6 labs + 11 micro-simulators) for derivations and numeric verification → complete the 4 zero-GPU workshops ([`workshops/01..04/`](../workshops/README_EN.md), 20 smoke tests: `6+3+5+6`, smoke check `.venv/bin/python scripts/omni_lab.py workshop smoke`).

From there, deepen your implementation workflow in four steps:

1. **Zero-leakage student workspace**: Fill in `todo_*` functions under `codes/chapters/ch*/student/` (`ch00`–`ch19`) and run `--mode student --check-student` (or `.venv/bin/python scripts/omni_lab.py check`) to verify implementations without leaking reference answers; pass `--param KEY=VAL` to test perturbed inputs.
2. **Parameterized A/B listening**: All 18 deterministic audio generators support `--guide --lang {zh,en}`; for `ch00`, `ch03`, `ch05`, `ch12`, `ch13`, and `ch15`, pass `--custom-*` flags to export gain-matched A/B WAV pairs, `MANIFEST.json`, and an offline `index.html` player to `/tmp/omni_custom_audio/<ch>` so you can hear sample-rate, bitrate, SNR, packet-loss, and reverberation trade-offs directly.
3. **End-to-end capstone**: Proceed to [HB-07 End-to-End Voice Agent & Omni SFT Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) and work through its four-stage `Stage A–D` roadmap and six-dimension rubric.
4. **14-day 9-station `Omni-Mini` zero-GPU build thread**: Follow the [14-day sprint schedule](../chapters_en/00_overview.md#omni-mini-14d) across Station 1a (`Ch00` PCM/causal SDPA) → Station 1b (`Ch02` receptive field & projector) → Station 2 (`Ch03` RVQ loop) → Station 3 (`Ch04` CTC marginals) → Station 4 (`Ch05` 1D OT-CFM) → Station 5 (`Ch06` Delay Pattern/TMRoPE) → Station 6 (`Ch09` 5-state duplex FSM) → Station 7 (`Ch10` `played_ms` rollback into `HB-07 Stage A`) → Stations 8a/8b (`Ch12–13` text-replay knee, DPO & GRPO) → Stations 9a/9b (`Ch14–15` hop-normalized RTF, hetero quant & 4-layer license sign-off).
