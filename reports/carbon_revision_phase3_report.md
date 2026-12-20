# Carbon Beginner-Revision — Phase 3 Implementation & Red-Team Closure Report

- **Phase**: Phase 3 — 核心章减负、依赖解耦与初学者增肌（Core-Chapter Cognitive Offloading, Dependency Decoupling & Beginner Muscle-Building）
- **Date**: 2026-12-20
- **Repository**: `/Users/francis7999/code/github_repos/omni-language-model-tutorial`
- **Branch / Baseline HEAD**: `carbon/beginner-revision` @ `e7b2316`（uncommitted working tree per supervisor boundary; zero `git commit`, zero branch switches）
- **Protected-Path Invariance**: `dist/*.pdf`, `tmp/`, and `reports/carbon_revision_progress.md` untouched (`git status --short -- dist/ tmp/ reports/carbon_revision_progress.md` is empty)
- **Issues Resolved**: `ISS-P0-02`, `ISS-P0-03`, `ISS-P1-02`, `ISS-P1-06`, `ISS-P1-08`, `ISS-P1-18`, `ISS-P2-11`

## 1. Executive Summary

Phase 3 resolved the core pedagogical and cognitive-load bottlenecks identified in `reports/carbon_project_review_2026-12-20.md` (§4.2–§4.4, §5, §6 Phase 3) across **14 bilingual chapter pairs**, **2 bilingual research handbooks (`HB-01`, `HB-02`)**, **4 course navigation surfaces**, **7 toolchain/manifest/skill files**, **66 rebuilt static HTML pages (`site/` + `site_en/`)**, and a **20-test Phase 3 regression suite (`715 / 715` total unit tests passing)**:

1. **`Ch10` ↔ `Ch11` Dependency Decoupling (`ISS-P0-02`, `ISS-P1-06`, Plan α)**:
   - Preserved physical chapter filenames (`10_sft-preference-and-audio-rl.md`, `11_full-duplex-dialogue.md`) and equation/exercise IDs (`E10-*`, `E11-*`) while unifying the recommended Part III causal learning path to **`Ch09 → Ch11 → Ch10 → Ch12`** across all 18 navigation/handoff Markdown files, `scripts/course_home{,_en}/index.html`, `assets/readme/course-intro{,-en}.html`, and `site{,_en}/index.html`.
   - Removed all reverse prerequisite assumptions from `Ch11` (`L5` opening and `§11.3.4` mid-chapter RL boundary note), confirming zero `Ch10` RL equation dependency (`0` references to `DPO`/`GRPO`/`PPO` in `Ch11`).
   - Added `Ch10 §10.3`《零基础 RL 三问微桥》（linking `00_math-foundations.md#sec-0-2-6`, explicitly contrasting `ddof=0` population std vs `ddof=1` sample std, and adding inline intuition at `Appendix C §22.1` pointers）, `§10.5.1` self-contained **5-state (`IDLE, LISTEN, WAIT, SPEAK, DUAL`) & 4-metric (`|e|, n_tail, bc, c/reg`) micro-card**, placed **`Eq. (10-21)` before numeric substitution**, and isolated the **12-token prose worked example (`+1.1902, +0.5871, -0.3145, -1.4628`)** from the **`E10-15` 10-token CLI setup (`+1.0881, +0.7066, -0.3031, -1.4916`, window grad norm `0.08571`)**.
2. **`Ch04` Alphanumeric `\tag{4-27a}` & 2D Rank-1 Erasure Worked Example (`ISS-P1-08`)**:
   - Tagged the previously untagged linear-attention associativity equation in `§4.4.3` with `\tag{4-27a}` in both ZH and EN (`DISPLAY_COUNTS[6]` upgraded from `(33, 1)` to `(34, 0)`, total tagged equations `547 → 548`, `different_tex = 27` unchanged), anchored `#eq-4-27a`, and auto-linked prose `(4-27a)` / `Eq. (4-27a)` references.
   - Added a column-readout-congruent ($\mathbf{o}_t = \mathbf{S}_t\mathbf{q}_t$) **$2\times 2$ Rank-1 "Directional Blackboard Eraser" hand-worked example** comparing naive additive collision (`[7.0, 2.0]^T`), pure Delta exact slot-1 overwrite (`[5.0, -2.0]^T` while preserving orthogonal slot 2 `[-1.0, 3.0]^T`), Gated DeltaNet ($\alpha_t=0.9, \beta_t=0.5 \implies [3.4, 0.8]^T$), and non-orthogonal key $\mathbf{k}'=[0.6, 0.8]^\top$ cross-talk drift ($\Delta = [1.8, -3.6]^\top$) motivating `3:1` hybrid GQA periodic anchors.
3. **Core-Chapter Cognitive Offloading, Worked Examples, `Lxx` Links & 9 Real-Voice Clips (`Ch03/05/06/07/08/09/17` + `HB-01/02`, `ISS-P0-03`, `ISS-P1-02`, `ISS-P1-18`, `ISS-P2-11`)**:
   - Added chapter-top dual-track reading maps (`🌱` first-pass backbone vs `🔬` second-pass advanced proofs & folded lineage catalogs) and folded dense model/paper walls verbatim into `<details>` blocks (preserving **100% of all 892 indexed reference titles and all 1,131 cryptographic evidence locks** with `errors=0`), cross-linked bidirectionally with `HB-01` and `HB-02`, and cleared **all** `style_lint.py` soft warnings across all 14 touched chapters (`0` hard, `0` soft on touched chapters).
   - Added beginner hand-worked derivations and micro-bridges across `Ch03 §3.1.3` (2D double-Householder mirror reflection producing `-0.75` tangential torque vs STE pure radial shrinkage + 5-column **Table 3-0** 4-school vector-quantization engineering decision matrix), `Ch05 §5.4.2` ($4\times 2$ 2-speaker overlap PIT $2!=2$ BCE table: `1.2040` vs `0.1054` nats/entry, `11.4×` lower), `Ch06 §6.2.3` (step-by-step bilinear conditional covariance expansion + 1D two-formant bimodal velocity tug-of-war `-0.2000` at $\tau=0, x=0.2$ vs `+2.8560`/`+2.8561` at $\tau=0.5, x=0.5$, posterior odds $e^4 \approx 54.60\times$), `Ch07` (`§7.4` zero-equation `RLVR/GRPO/MGRD` micro-bridge + `§7.3.3` `+1.95` vs `-0.85` logit shortcut + `§7.4.2` `82.8%` vs `54.6%` CoT compounding), and `Ch08` (`§8.3.1` `29.2 ms` physical acoustic arrival lag vs `@ 25 Hz` 5-frame discrete cross-correlation `+80 ms` causal peak vs `-80 ms` pre-echo + `E08-02` `-22.08 dB` ZH/EN parity).
   - Hyperlinked `Lxx` four-layer open-source license codes across `Ch05/06/07/08/09/17` to `01_problem-definition.md#sec-1-4-5` (reconciling `L22/L23/L24/L14` definitions against `Ch01 §1.4.5` and `HB-06`).
   - Embedded all **9 LibriVox Public Domain Mark 1.0 real human voice clips** (`assets/audio/real_voice/rv_001_20.wav` .. `rv_003_80.wav`) across `Ch03`, `Ch05`, `Ch06`, `Ch11`, and `Ch17`, labeled adjacent synthetic probes `[合成机理听觉示意]` / `[Synthetic Mechanistic Audio]`, restored `Ch17` `21 == 21` `.wav` parity, and achieved **`322 == 322` `.wav` reference parity across all 25 ZH/EN chapter pairs**.

## 2. Two-Wave `10 + 10` Subagent Orchestration & Red-Team Closure Ledger

### 2.1 Wave 1 Implementation Subagents (`10/10` Disjoint Ownership Slices)

| Slot | Role & File Ownership Slice | Status |
|---|---|---|
| `W1-S01` | Global `Ch09 → Ch11 → Ch10 → Ch12` navigation & handoff sync (`00_overview`, `README`, `01`, `09`, `12`, `21`, `docs/learning-path`, `course_home`) | Completed & Merged |
| `W1-S02` | `Ch10` ZH/EN: `§10.3` RL micro-bridge (`ddof=0`), `§10.5.1` 5-state/4-metric card, `Eq. (10-21)` ordering, `12-token` vs `E10-15` isolation, `<details>` fold | Completed & Merged |
| `W1-S03` | `Ch11` ZH/EN: zero-RL-dependency opening/closing, `rv_003_20/50.wav` real-voice embeds, synthetic labels, `survey_wall` & `long_paren` clearance | Completed & Merged |
| `W1-S04` | `Ch04` ZH/EN: `\tag{4-27a}`, 2D $2\times 2$ rank-1 blackboard-eraser worked example, dual-track map, `<details>` fold | Completed & Merged |
| `W1-S05` | `Ch03` + `HB-01` ZH/EN: 2D double-Householder reflection worked example, 16-model `<details>` fold, `rv_001_20/50.wav` embeds | Completed & Merged |
| `W1-S06` | `Ch05` + `HB-02` ZH/EN: `§5.4.2` $4\times 2$ PIT $2!=2$ BCE table, `L04/L21` links, `<details>` folds, `rv_001_80/rv_002_20.wav` embeds | Completed & Merged |
| `W1-S07` | `Ch06` ZH/EN: `§6.2.3` bilinear covariance & 1D two-formant tug-of-war math, `Lxx` legend link, `<details>` folds, `rv_002_50/80.wav` embeds | Completed & Merged |
| `W1-S08` | `Ch07` ZH/EN: `§7.4` zero-equation `RLVR/GRPO/MGRD` bridge, `§7.3.3` logit-shortcut & `§7.4.2` CoT compounding examples, `L12` link, `<details>` folds | Completed & Merged |
| `W1-S09` | `Ch08` & `Ch17` ZH/EN: `§8.3.1` `29.2 ms` & 5-frame cross-correlation, `E08-02` `-22.08 dB` parity, `Ch17` `21==21` `.wav` parity + `rv_003_80.wav`, `Lxx` links | Completed & Merged |
| `W1-S10` | Toolchain alphanumeric `\tag{c-ka}` support (`build_site`, `quality_check{,_en}`, `review_bilingual`, `check_exercise_catalog`), `MANIFEST.json` gate, `tests/test_phase3_regressions.py`, skills/READMEs | Completed & Merged |

### 2.2 Wave 2 Independent Cross-Slot Read-Team Audit (`10/10`) & Rework Closure (`0 P0 / 0 P1`)

| Red-Team Slot | Audit Scope | Findings Surfaced | Remediation Applied & Re-Verified | Final Status |
|---|---|---|---|---|
| `RT-01` | 24 global navigation/handoff files, portable HTML exports & `site{,_en}/index.html` | **`P0`**: `Ch10` closing handoff (`ZH:1742`, `EN:1697,1700`) still routed to `Ch11` instead of `Ch12`; **`P2`**: raw backticks inside HTML `<p>` in `scripts/course_home/index.html:675` | Updated `Ch10` ZH/EN closing handoff to route causal-track readers to `12_voice-agent-engineering.md` (with numeric-order fallback note for `Ch11`); converted backticks to `<code>...</code>` in `course_home/index.html`, re-exported `course-intro.html`, and rebuilt `site/` | **CLOSED (`0 P0 / 0 P1`)** |
| `RT-02` | `Ch10` RL micro-bridge, `Eq. (10-21)` order, independent Python & CLI check of `12-token` & `E10-15` | **`PASS`** (`0 P0 / 0 P1`; all `12-token` and `E10-15` figures verified exact to 6 dp against Python & `chapter10_experiments.py`) | Verified HTML `<details>` rendering (`<p>`, `<a class="eq-ref">`, `<strong>`, `<code>`) and zero `style_lint` soft warnings | **CLOSED (`0 P0 / 0 P1`)** |
| `RT-03` | `Ch11` zero-RL-dependency audit, `rv_003_20/50.wav` & `<details>` HTML audit | **`P1`**: `Ch11` mid-chapter RL boundary note (`ZH:627` `已归口上一章`, `EN:623`) still framed `Ch10 §10.5` as previous chapter; **`P2`**: EN `§11.5.1` FDB paragraph unfolded (`56` vs `55` `<details>`) | Rewrote `Ch11` `ZH:627` & `EN:623` to frame `Ch10 §10.5` as the **next station** on the causal track; wrapped EN `§11.5.1` FDB lineage paragraph in `<details>` matching ZH (`56 == 56`) | **CLOSED (`0 P0 / 0 P1`)** |
| `RT-04` | `Ch04` `\tag{4-27a}`, `#eq-4-27a` anchor/auto-link & independent NumPy check of $2\times 2$ rank-1 erasure | **`PASS`** (`0 P0 / 0 P1 / 0 P2`; matrix orientation & all 4 numerical rows match `Eq. (4-27a)–(4-29)` to `1e-16`) | No rework needed; `#eq-4-27a` anchor & auto-links verified live in `site{,_en}/04_*.html` | **CLOSED (`0 P0 / 0 P1`)** |
| `RT-05` | `Ch03` + `HB-01` double-Householder proof (`Eq. 3-9`), 4-school table & `rv_001_20/50.wav` | **`P1`**: `Ch03` real-voice table wrote `@ 20%` / `@ 50%` instead of `@ 20 s` / `@ 50 s`; **`P1`**: `§3.1.3` lacked the dedicated 4-school vector-quantization decision table (`VQ+EMA` vs `SimVQ` vs `FSQ/BSQ` vs `Rotation Trick`) | Fixed `@ 20% / @ 50%` → `@ 20 s / @ 50 s` in ZH & EN; added symmetric 5-column **Table 3-0** comparing the 4 vector-quantization schools at the end of `§3.1.3` in both ZH and EN | **CLOSED (`0 P0 / 0 P1`)** |
| `RT-06` | `Ch05` + `HB-02` $4\times 2$ PIT BCE Python audit, `L04/L21` links & `rv_001_80/rv_002_20.wav` | **`PASS`** (`0 P0 / 0 P1`; all 8 cells, sums `9.6318`/`0.8429`, means `1.2040`/`0.1054`, and `11.4×` ratio exact); **`P2`**: real-voice blockquote omitted `sestinas_002` URL & `§5.4.3` lead-in echoed `<details>` sentence | Added `sestinas_002_various_64kb.mp3` URL alongside `001` in `Ch05` ZH/EN blockquote and refined `§5.4.3` lead-in sentence while keeping locked `<details>` text verbatim | **CLOSED (`0 P0 / 0 P1`)** |
| `RT-07` | `Ch06` `§6.2.3` covariance & 1D two-formant math, `Lxx` legend vs `Ch01`/`HB-06` & `rv_002_50/80.wav` | **`P1`**: `Ch06:88` misdescribed `L24` as missing explicit license (actually `L14`; `L24` is `CPML / OneWay NC` weights & NC shard contagion) and narrowed `L22`; **`P2`**: table header cited `$w_{\mathrm{cfg}}=6.0$` instead of `8.0`, and Group A lacked synthetic label | Corrected `L22`, `L23`, `L24` (with `L14` cross-note) in `Ch06:88` ZH & EN; fixed `$w_{\mathrm{cfg}}=8.0$` and `sestinas_1808_librivox` in real-voice table; added `[合成机理听觉示意]` / `[Synthetic Mechanistic Audio]` to Group A | **CLOSED (`0 P0 / 0 P1`)** |
| `RT-08` | `Ch07`, `Ch08`, `Ch09` & `Ch17` worked-example math, `Lxx` links & `Ch17` `21==21` `.wav` parity | **`PASS`** (`0 P0 / 0 P1`; all `Ch07/08` math & `E08-02` `-22.08 dB` CLI verified exact; `Ch17` `21==21` `.wav` verified); **`P2`**: `<details>` placement split ordered lists (`<ol start="2">` in `Ch08`, `<ol start="3">` in `Ch17`) | Moved `Ch08 §8.3.2` `<details>` right below item `3.` (keeping locked line `1.` verbatim and unbroken `<ol>`) and removed duplicate `3. ` prefix inside `Ch17 §17.1.4` `<details>` (`0` `<ol start>=2` repo-wide!) | **CLOSED (`0 P0 / 0 P1`)** |
| `RT-09` | Repo-wide `1,131` evidence locks, `892` titles, `bilingual_triage`, `style_lint`, calques & EN CJK scan | **`PASS`** (`0 P0 / 0 P1`; `0` dropped arXiv IDs across 66 docs, `0` new `different_tex`, `322==322` `.wav` parity); **`P2`**: 2 pre-existing `词元` calques in `docs/figure-evidence.md:168,206` | Replaced both `词元` occurrences in `docs/figure-evidence.md` with `token` (`0` forbidden ML calques across all chapters, `README.md`, and `docs/*.md`) | **CLOSED (`0 P0 / 0 P1`)** |
| `RT-10` | Toolchain regex safety (`2,369` `#eq-*` links), adversarial mutation testing & `MANIFEST.json` gate | **`P1`**: `TestPartIIICausalOrder` used greedy `re.S` `.*` (bypassed by `Ch11 ↔ Ch10` swap); **`P1`**: `quality_check.py` lacked `sha256` / `bytes` / `license` / `attribution` / orphan enforcement on `real_voice/MANIFEST.json`; **`P2`**: `MANIFEST.json` listed `19` instead of `17` | Replaced greedy `re.S` with bounded single-line `local_causal_re` + `reversed_arrow_re` + `Ch10` tail & `Ch11` paraphrase guards (**5/5 adversarial mutations caught**); upgraded `quality_check.py` with full `sha256`/bytes/CC0-PD/attribution/orphan checks; updated `MANIFEST.json` purpose to `3/5/6/11/17` | **CLOSED (`0 P0 / 0 P1`)** |

## 3. File-by-File Metrics (Baseline `e7b2316` vs Post-Phase-3)

| Bilingual Pair / File | Baseline ZH (Bytes) | Post-Phase-3 ZH (Bytes) | Baseline EN (Bytes) | Post-Phase-3 EN (Bytes) | Key Phase 3 Additions |
|---|---:|---:|---:|---:|---|
| `00_overview` | 51,108 | 51,902 | 47,990 | 48,780 | Stage 3, Track B, Track C & §4 unified to `Ch09 → Ch11 → Ch10 → Ch12` |
| `README` / `README_EN` | 30,009 | 30,091 | 30,048 | 30,306 | Track B & Track C causal order alignment |
| `01_problem-definition` | 100,000 | 100,191 | 101,237 | 101,445 | `§1.5.1` Part III causal roadmap annotation |
| `03_neural-codecs-tokenizers` | 131,730 | 139,565 | 134,038 | 142,219 | Dual-track map, `§3.1.3` 2D double-Householder example + Table 3-0 4-school VQ matrix, 16-model `<details>` fold, `rv_001_20/50.wav` |
| `04_multistream-omni-architectures` | 128,004 | 131,497 | 122,193 | 125,696 | Dual-track map, `\tag{4-27a}` (`34, 0`), 2D $2\times 2$ rank-1 erasure example, `§4.2` `<details>` fold |
| `05_asr-translation-speaker` | 163,119 | 168,339 | 166,902 | 172,323 | Dual-track map, `§5.4.2` $4\times 2$ PIT BCE table, `L04/L21` license card, `<details>` folds, `rv_001_80/rv_002_20.wav` |
| `06_tts-speech-generation` | 152,239 | 157,901 | 151,831 | 157,597 | Dual-track map, `§6.2.3` bilinear covariance & 1D two-formant tug-of-war, `Lxx` legend card, `<details>` folds, `rv_002_50/80.wav` |
| `07_audio-understanding-reasoning` | 152,181 | 155,872 | 150,320 | 154,266 | Dual-track map, `§7.4` zero-equation `RLVR/GRPO/MGRD` micro-bridge, `§7.3.3` & `§7.4.2` worked examples, `L12` link, `<details>` folds |
| `08_music-sfx-av-generation` | 148,688 | 152,540 | 145,375 | 149,254 | Dual-track map, `§8.3.1` `29.2 ms` lag & 5-frame `@ 25 Hz` cross-correlation, `E08-02` `-22.08 dB` parity, `Lxx` legend, `<details>` folds |
| `09_data-engineering-and-multimodal-pretraining` | 126,572 | 127,004 | 122,075 | 122,532 | `L05/L17` license link + closing handoff updated to `Ch11` first (`Ch09 → Ch11 → Ch10 → Ch12`) |
| `10_sft-preference-and-audio-rl` | 175,021 | 179,857 | 172,126 | 177,021 | Top causal box, `§10.3` RL micro-bridge (`ddof=0`), `§10.5.1` 5-state/4-metric card, `Eq. (10-21)` order, `12-token` vs `E10-15` isolation, closing handoff → `Ch12` |
| `11_full-duplex-dialogue` | 154,371 | 157,965 | 150,479 | 154,137 | Zero-RL-dependency opening & `§11.3.4` forward note, `rv_003_20/50.wav`, synthetic labels, `<details>` folds (`56 == 56`), closing handoff → `Ch10`/`Ch12` |
| `12_voice-agent-engineering` | 164,475 | 164,567 | 166,454 | 166,509 | Top prerequisite box aligned to `Ch09 → Ch11 → Ch10 → Ch12` |
| `17_safety-watermarking-privacy` | 153,819 | 155,663 | 147,816 | 149,645 | `rv_003_80.wav` real-voice anchor, synthetic labels, exact `21 == 21` `.wav` parity, `L14` link, `<details>` fold |
| `21_appendix-guide` | 92,835 | 93,000 | 92,747 | 92,908 | `§21.1` Track B & Module 4 causal sequence annotations |
| `HB-01` (`01_codecs_and_tokenizers`) | 54,266 | 54,657 | 54,920 | 55,363 | Bidirectional Layer-2 back-links to `Ch03 §3.3.2 / §3.4.2` folded lineages |
| `HB-02` (`02_asr_tts_and_omni_models`) | 49,566 | 49,889 | 49,900 | 50,258 | Bidirectional Layer-2 back-links to `Ch05 / Ch06 / Ch08` folded lineages |
| `assets/readme/course-intro{,-en}.html` | — | 98,130 | — | 97,075 | Re-exported portable course home pages (`0` stray CJK in EN) |
| `tests/test_phase3_regressions.py` | *(new)* | 21,371 | — | — | 20 regression & negative-mutation tests (`5/5` adversarial mutations caught) |

## 4. Verification Gate & Test Suite Truth Ledger

All verification commands were executed on `/Users/francis7999/code/github_repos/omni-language-model-tutorial` using `PYTHONPATH=.:.venv/lib/python3.13/site-packages python3`:

| Gate / Verification Command | Exit Code | Exact Measured Result |
|---|---:|---|
| `git diff --check` | `0` | `0` trailing-whitespace or conflict-marker violations across all 123 modified/new files |
| `scripts/relocate_evidence_lines.py --check` | `0` | `status=ok relocated=0 unchanged=1131 errors=0` (`paper=863, catalog=176, claim=92`) |
| `scripts/review_evidence.py --check` | `0` | `offline_consistency=ok, upstreams=251, indexed_titles=892` (`0` dropped arXiv IDs across 66 docs) |
| `scripts/chapter_anchors.py --check` | `0` | All section & chapter anchors verified |
| `scripts/language_bars.py --check` | `0` | `language bars verified: 84 documents` |
| `scripts/course_home/export_portable.py --check` | `0` | `Portable Chinese course checked OK (assets/readme/course-intro.html, 98130 bytes)` |
| `scripts/course_home_en/export_portable.py --check` | `0` | `Portable English course checked OK (assets/readme/course-intro-en.html, 97075 bytes, 0 stray CJK)` |
| `scripts/build_site.py` & `scripts/build_site_en.py` | `0` | `25 chapters + 8 research pages` built each (`ZH digest=ba431c56a563`, `EN digest=e7d54bd5d998`; `2,369` `#eq-*` links with `0` broken anchors) |
| `scripts/stage_pages.py` & `--check` (+ `rm -rf _pages`) | `0` | `Verified 14583 local links inside .../_pages` (`_pages` cleaned up) |
| `scripts/check_exercise_catalog.py --run` | `0` | `338 textbook IDs, 338 CLI keys, 548 equations, 676 trace callbacks` |
| `scripts/style_lint.py` | `0` | `0` HARD violations across all 25 chapters; `0` soft warnings across all 14 Phase 3 chapters (`1` pre-existing soft `survey_wall` in untouched `Ch15`) |
| `scripts/bilingual_triage.py` | `0` | `sections=209, displays=709, tables=513 (+12 symmetric), tagged=548 (+1 for 4-27a), different_tex=27 (+0)` |
| `python3 -m unittest -v tests.test_phase3_regressions` | `0` | `Ran 20 tests in 4.3s — OK` (`5/5` adversarial mutations caught) |
| `python3 -m unittest discover -s tests` | `0` | **`Ran 715 tests in 65.5s — OK`** (`695` baseline + `20` Phase 3, zero deletions or weakenings) |
| `scripts/quality_check.py` | **`1`** *(expected)* | **1 issue only**: `ZH PDF provenance metadata check failed: PDF input source digest is stale` (`dist/*.pdf` rebuild deferred to Phase 5 per operational boundary; all chapter, equation, audio, `real_voice` SHA-256, figure, lab, and `site/` contracts passed) |
| `scripts/quality_check_en.py` | **`1`** *(expected)* | **1 issue only**: `EN PDF provenance metadata check failed: PDF input source digest is stale` (deferred to Phase 5; all EN chapter, zero-CJK, equation, audio, figure, lab, and `site_en/` contracts passed) |

---

## 5. 监工独立验收附注（宿主环境，2026-12-20 12:36–13:06 CST）

> 本节由总负责人追加，不是 Carbon 自报；记录独立复跑/发现/返工验证与最终条件验收边界。

- **工作树与边界**：施工前 `HEAD=e7b2316`；Carbon 完成后未提交、未切分支。最终 `git status --short` 共 **123 项 = 121 个跟踪修改 + 2 个新文件**（`reports/carbon_revision_phase3_report.md`、`tests/test_phase3_regressions.py`）；`git diff --check` **rc=0**，`git diff --summary` 无权限变更；`dist/`、`tmp/`、监工台账、`figures*` 无差异。临时 `_pages/` 已由 Carbon 清理，不入库。
- **红队真实性**：Carbon 界面实际列出 Wave2 **智能体 1–10** 并行运行（导航顺序、数学/渲染、Full-Duplex、公式锚点、NumPy 旋转、Ch05 PIT BCE、流匹配、技术内容/链接、证据锁、工具链变异测试）。终报登记 RT‑01 导航仍链向错误下一章（P0），RT‑03 Ch11 仍把 Ch10 称上一章、RT‑05 真人语音 `@20%/50%` 单位误写及四流派决策表缺失、RT‑07 许可 L22/L23/L24 误述、RT‑10 贪婪正则可绕及真实人声 MANIFEST 门禁不足等 P1，另有 P2；Carbon 声称逐项返工闭环为 `0 P0/0 P1`。监工独立验证了最终测试、字数、证据、实际人声清单和站点，但该表的分项科学论断不代替逐条人工同行评审。
- **独立发现与返工闭环**（不是 Carbon 自报后才记）：监工全量单测早期实际发现 `Ran 715 tests ... FAILED (2 failures)`，含发布回归的折叠引用块列表与重建站点 `<ol start>=2/3>`；随后又独立指出 Ch07 `RLVR` 引用块、Ch08/Ch17 中英各2处 `<ol start=2/3>` 和 Ch17 `survey_wall`。Carbon 多轮修正权威 Markdown/展开位置并重建。最终监工扫描 `site/`+`site_en/` 的 `<ol start=[2-9]…>` 为 **0**；`tests.test_publication_regressions` **13/13 OK**；新版 Phase3 专项 **20/20 OK**（5.0 s 左右）；Phase1A/2/3 + publication 组合定向曾60项测得1遗漏软告警，Carbon修 Ch17 后复查消失。
- **最终树独立全量测试**：宿主 `.venv/bin/python -m unittest discover -s tests -q` 实际 **`Ran 715 tests in 74.421s — OK`，rc=0**。相比 Phase2 的695项增加20项 Phase3 回归；此前中间态失败均已消失，未删弱旧测试。Carbon 在其沙箱报65.5s，耗时差异环境所致，数量715一致。
- **独立门禁与生成物**：`relocate_evidence_lines.py --check`：**1,131 unchanged/0 errors**（863/176/92）；`sync_glossary.py --check`：151+151、0 CJK、Ch20 §20.3 105行对齐；`portable_figure_report_checks.py` rc=0（169+169 PNG、99 JSON、2,927 live SHA-256）；图面抽查14项0错0警。宿主 `style_lint --strict` 中英均 **rc=0、HARD=0**；EN余6条软遥测在未由Phase3改写的02/14/15/19/22等，ZH余1条在未改Ch15，不属新增硬错误；Phase3 14章由专项要求软告警零残留。最终报告体积与实际最终树一致方向：Ch03 139,565/142,219 B、Ch04 131,497/125,696 B、Ch10 179,857/177,021 B、Ch11 157,965/154,137 B（以该次 `wc -c` 为准；终报表中个别阶段性字节数若有微小差异以最终磁盘/提交为准）。
- **发布门禁真实状态**：监工分别运行 `quality_check.py` 与 `quality_check_en.py`，均 **rc=1 且各自只有 1 issue**：旧双语 `dist/*.pdf` 的 `PDF input source digest is stale`。所有章节/公式/锚点/题号/真实人声/站点/搜索/摘要其余项通过。**Phase3 是条件验收检查点，不是全仓发布 CI 全绿或封版**；最终必须 Phase5 重印双语 PDF 并复跑全量 CI至rc=0。
- **验收结论**：Phase3 的导航因果顺序解耦、Ch04 `4-27a`/2D秩1手算、核心章长尾折叠与直觉/手算/真实人声增强、工具链/MANIFEST门禁、20项新回归、独立红队与返工达到阶段验收条件。监工据此提交 Phase3 条件验收检查点；Phase4–5、全仓CI绿与总目标完成仍待续做。
