# Carbon Beginner-Revision — Phase 4 Architecture Plan, Ownership Matrix & Execution Report

- **Phase**: Phase 4 — 做中学闭环：学生填空旁路、参数化音频/改参试听、HB-07 初学者指引（Learning-by-Doing Loop: Bypass Student Fill-in Scaffolds, Parameterized Audio Tweak-and-Listen & HB-07 Beginner Capstone Guide）
- **Date**: 2026-12-20
- **Repository**: `/Users/francis7999/code/github_repos/omni-language-model-tutorial`
- **Branch / Baseline HEAD**: `carbon/beginner-revision` @ `140cc60`（zero `git commit`, zero branch switches）
- **Protected-Path Invariance**: `dist/*.pdf`（deferred to Phase 5）, `tmp/`, `reports/carbon_revision_progress.md`, `codes/chapters/**/core/*.py`, `codes/chapters/ch00/io_contracts.py`, and all `121` canonical `codes/chapters/*/audio/*.wav` (`112` synthetic + `9` LibriVox recorded) **0 modifications**
- **Blueprint Issues Closed**: `ISS-P1-14`, `ISS-P2-03`, `ISS-P2-04`, `ISS-P2-05`, `ISS-P2-06`, `ISS-P2-13`
- **Final Quality Verdict**: **`0 P0 / 0 P1`** across all 10 independent Red-Team audit dimensions; **`732/732` unit tests PASS (`rc=0`)** (`715` baseline + `17` new hardened Phase 4 tests)

---

## 1. Phase 4 Deliverables & Architectural Closure

### 1.1 Bypass `--mode {ref,student}` Student Scaffolds (`ISS-P1-14`, `ISS-P2-05`, `ISS-P2-13`)
- **Zero-Disruption Reference Mode (`--mode ref`)**:
  - `codes/chapters/**/core/*.py` and `codes/chapters/ch00/io_contracts.py` have **0 diffs**.
  - `codes/chapters/ch00/cli_runner.py` remains 100% pure Python stdlib (`0` third-party / `numpy` imports), preserving exact `--mode ref` default output across all `338` CLI exercise keys, `676` trace callbacks, `--list`, `--trace`, `--json`, and `run_all()`.
  - Narrowed broad exception catch in `cli_runner.py` to explicit runtime/numerical exception tuples (`ISS-P2-13`) and hardened `_coerce_param_value()` to reject Python underscore-separated numeric literals (`'1_0'`), booleans disguised as ints, and NaN/Inf overrides (`rc=2`).
- **48 Blind-Solvable Student Fill-in Micro-Labs (`codes/chapters/ch00..ch19/student/{__init__.py,stubs.py}`)**:
  - Every chapter `ch00`..`ch19` exposes `STUDENT_TASKS` (`2`–`3` core mechanism tasks per chapter, **48 tasks total**; 0 `.core` imports in `stubs.py`).
  - Unimplemented `todo_*` stubs raise `StudentTodoError` (`status: INCOMPLETE`) with exact textbook equation numbers, input/output shapes, and deterministic invariants—never fake placeholder numbers.
  - Every stub docstring specifies 100% of formulas, canonical fixture inputs passed from `student/__init__.py`, tie-breaking rules, periodic vs. symmetric window conventions, RNG consumption order, and rounding rules—verified **blind-solvable** across all 48 tasks at both default and alternate `--param KEY=VAL` overrides, with 100% output-key schema parity between `--mode ref`, `--mode ref --param`, and `--mode student`.
- **Zero-Oracle-Leakage Verification Engine (`--check-student`) & Subprocess Exit Codes**:
  - `--check-student` compares student outputs against in-memory reference oracles and emits strictly redacted diagnostics (`PASS`, `INCOMPLETE`, `TYPE_MISMATCH`, `KEY_MISMATCH`, `SHAPE_MISMATCH`, `NON_FINITE`, `VALUE_MISMATCH`, `RUNTIME_ERROR`) with mismatched key paths, actual shapes, coarse relative-error magnitude buckets (`1e-6..1e-4`, `1e-4..1e-2`, `1e-2..1e-1`, `>=1e-1`), and hint text—**never printing reference float values, exact diffs, or raw tracebacks** in human or `--json` mode.
  - Fixed standalone `main()` runners in `ch09`, `ch14`, `ch15`, `ch16` and `appendix_a/b/c` so `python3 -m codes.chapters.<ch>.chapter<NN>_experiments --mode student --check-student` propagates exit code `1` on incomplete/failing stubs (and `1` on appendices without student tasks) across all `23/23` chapter & appendix CLI entrypoints.
- **Public `Ch09` Exercise Wrappers (`ISS-P2-05`)**:
  - Exported public `solve_e09_01`..`solve_e09_12` wrappers in `__all__` of `codes/chapters/ch09/chapter09_experiments.py`.

### 1.2 Parameterized Audio / Tweak-and-Listen & Bilingual `--lang` (`ISS-P2-04`, `ISS-P2-03`)
- **18/18 Bilingual `--guide --lang {zh,en}` Coverage**:
  - Upgraded all remaining `16` `generate_ch*_audio.py` scripts (bringing total coverage to **`18/18`** audio suites: `ch00, ch02..ch13, ch15..ch19`) with `--lang {zh,en}`.
  - Verified `--guide --lang en` contains **0 CJK characters** across all 18 generators, and every `.wav` filename mentioned in `format_listening_guide()` matches that chapter's canonical `audio/MANIFEST.json` 1-to-1.
- **Legacy Chapter-Number Function Renames with Backward-Compatible Aliases (`ISS-P2-03`)**:
  - Renamed legacy chapter-numbered entrypoints in `8` audio generators (`ch10, ch11, ch12, ch13, ch15, ch16, ch17, ch19` → `synthesize_all_ch<NN>_assets` + legacy aliases) and `codes/chapters/appendix_c/verify_gate3.py` (`verify_sec_22_1..6_*` + `verify_sec_21_1..6_*` aliases).
- **6 Parameterized Tweak-and-Listen Suites (`ch00, ch03, ch05, ch12, ch13, ch15`)**:
  - Implemented customizable parameter synthesis & offline bilingual A/B listening benches across 5 core physical dimensions:
    1. `ch00`: `--custom-sr` (aliasing) & `--custom-bits` (PCM bit-depth quantization / TPDF dither)
    2. `ch03`: `--custom-q` / `--custom-fsq-levels` (RVQ/FSQ bitrate) & `--custom-overlap-ms` (chunk boundary click/crossfade)
    3. `ch05`: `--custom-snr-db` (additive noise SNR) & `--custom-sir-db` (two-talker overlap SIR, calibrated to exact `0.0 dB` RMS SIR on `ref_overlap_0db.wav`)
    4. `ch12`: `--custom-loss-rate` & `--custom-burst-prob` (Gilbert-Elliott packet loss & PLC degradation)
    5. `ch13`: `--custom-vocoder-bits` (vocoder weight quantization) & `--custom-ode-steps` (few-step CFM Euler steps)
    6. `ch15`: `--custom-rt60` (reverberation), `--custom-oa-alpha` (observation-addition floor), `--custom-azimuth-deg` (FOA spatial collapse), & `--custom-comb-ms` (hearing-aid comb-filter delay)
  - All custom exports default to `/tmp/omni_custom_audio/<ch>` (`--custom-out`), refuse (`rc=2`) to overwrite canonical `codes/chapters/ch*/audio/` directories or out-of-range parameters, apply shared-group export gain (never per-file peak normalization) + 20 ms $\sin^2$ fade-in/out at 16 kHz PCM16, and emit both `MANIFEST.json` (`license: "MIT"`, physical metrics only, 0 fabricated MOS) and offline zero-CDN / zero-autoplay / `.vol-warn` bilingual `index.html`.
  - Refreshed `generator_inputs` SHA-256 digests in all `18` canonical `codes/chapters/ch*/audio/MANIFEST.json` files while keeping all `112` canonical synthetic WAVs and `9` LibriVox WAVs byte-for-byte identical.

### 1.3 `HB-07` Bilingual Beginner Capstone Guide (`ISS-P2-06` + End-to-End Pedagogical Loop)
- Upgraded `codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md` (`90.5 KB`) and `codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md` (`91.1 KB`) in strict ZH/EN structural parity while preserving all `5` locked H2 headings, all `9` active arXiv IDs, and 100% `TestCapstone` code execution compatibility:
  - **`§1.3` Prerequisite Self-Check & Workspace File Layout (`ISS-P2-06`)**: Added explicit `~/omni-capstone/{ws1,ws2}` directory tree instructing beginners to save `§2.1` as `phantom_rollback.py` first, and placed a friendly `try: from phantom_rollback import PhantomRollbackController except ModuleNotFoundError` guard **above** third-party imports (`websockets`, `silero_vad`) in `§2.2` so missing local files produce an immediate actionable message even in minimal environments.
  - **`§1.4` Four-Stage Progressive Roadmap (`Stage A` → `Stage D`)**: Structured beginner progression from zero-GPU state-machine & data-contract simulation (`Stage A`) → local loopback transport & causality probes (`Stage B`) → tiny-config LoRA/DPO smoke verification (`Stage C`) → full capstone acceptance (`Stage D`).
  - **`§2.6` & `§3.5` JSON Metric Interpretation, Intermediate Debugging Probes & Beginner Pitfalls**: Added concrete physical interpretation tables, 3-step intermediate tensor/state inspection probes, and high-frequency failure troubleshooting guides for both Workstream 1 (Full-Duplex Voice Agent) and Workstream 2 (Omni SFT & DPO).
  - **`§4.3` Quantitative Capstone Acceptance Rubric & Cross-Chapter Reflection**: Added a 6-dimension quantitative pass/fail rubric table and 4 cross-chapter mechanism reflection prompts.

### 1.4 Docs, Skills, Site/Search, Figure Provenance Refresh & Regression Suites
- Updated `HB-05` (`05_exercises_audio_and_labs.md` ZH/EN, including `STUDENT_TASKS` indexing and contiguous `<details>` blocks preserving `<ol>` numbering), `HB-00` (`research{,_en}/README.md`), `docs/{audio-listening,learning-path}.md`, `codes/chapters/README{,_EN}.md`, and `.agents/skills/{omni-exercises-and-kernels,omni-audio-lab-authoring}/SKILL.md`.
- Replaced forbidden ZH calque `分词器` with `tokenizer` in `codes/chapters/ch01/chapter01_experiments.py:426`.
- Refreshed 5 Part-2 quantitative figures (`fig57`, `fig61`, `fig69`, `fig87`, `fig160` ZH/EN PNGs + JSON reports + `reports/quant_part2_data.json`) via authoritative `scripts/make_quant_part2.py` and `scripts/make_figures_en.py scripts/make_quant_part2.py --strict-layout` after `cli_runner.py` and `verify_gate3.py` digest updates (`2,927/2,927` SHA-256 provenance digests verified).
- Rebuilt `site/` (`digest=d0a53014b2bf`) and `site_en/` (`digest=999a020d6beb`) and verified `14,594` local links via `scripts/stage_pages.py --check`.
- Added `tests/test_student_stubs.py` (`8` tests) and `tests/test_phase4_regressions.py` (`9` tests) = **`17` new regression tests** (`732` total).

---

## 2. Subagent Execution & Red-Team Audit Ledger

### 2.1 Wave 1 — Parallel Implementation Subagents (`10/10 COMPLETED`)

| Slot | Subagent ID | Scope | Outcome |
| :--- | :--- | :--- | :---: |
| `W1-S01` | `c_782466940c717cfb` | `codes/chapters/ch00/cli_runner.py` dual-mode & redacted `--check-student` engine | `COMPLETED` |
| `W1-S02` | `c_95f071c382adfbcc` | `ch00..ch04/student/{__init__.py,stubs.py}` (`13` tasks) | `COMPLETED` |
| `W1-S03` | `c_3e1d8bd0245cf2ab` | `ch05..ch09/student/{__init__.py,stubs.py}` (`12` tasks) + `ch09` `solve_e09_01..12` | `COMPLETED` |
| `W1-S04` | `c_2d829c4f404cd411` | `ch10..ch14/student/{__init__.py,stubs.py}` (`13` tasks) | `COMPLETED` |
| `W1-S05` | `c_b95fc41341a22511` | `ch15..ch19/student/{__init__.py,stubs.py}` (`10` tasks) + `appendix_c/verify_gate3.py` rename | `COMPLETED` |
| `W1-S06` | `c_dd19cd10e483f5d6` | `ch00,02..06` `--lang` + `ch00,03,05` `--custom-*` tweak-and-listen suites | `COMPLETED` |
| `W1-S07` | `c_11b6d558cd22b6f8` | `ch07..12` `--lang` + `ch10..12` renames + `ch12` `--custom-*` suite | `COMPLETED` |
| `W1-S08` | `c_6a41782832699d3a` | `ch13,15..19` `--lang` + `ch13,15..17,19` renames + `ch13,15` `--custom-*` suites | `COMPLETED` |
| `W1-S09` | `c_8d478a2365ed52eb` | `HB-07` ZH & EN beginner capstone guide upgrade (`ISS-P2-06`) | `COMPLETED` |
| `W1-S10` | `c_0a411935bd36afbd` | `HB-05`, `HB-00`, `docs/`, `README*`, skills & `test_student_stubs.py` / `test_phase4_regressions.py` | `COMPLETED` |

### 2.2 Wave 2 — Independent Read-Only Red-Team Subagents (`10/10 COMPLETED`)

| Audit Slot | Subagent ID | Target Slice | Raw Findings | Post-Wave-3 Status |
| :--- | :--- | :--- | :---: | :---: |
| `RT-01` | `c_cb69496ca93f9aff` | `cli_runner.py`, zero-leakage & 23 CLI subprocess runners | `0 P0, 5 P1, 1 P2` | **`0 P0 / 0 P1`** (`ch09/14/15/16` + `appendix_a/b/c` exit codes & `'_'` literal guard fixed) |
| `RT-02` | `c_c90865d35b26b288` | `ch00..ch04/student` (`13` tasks) blind-solve & terminology | `0 P0, 1 P1, 6 P2` | **`0 P0 / 0 P1`** (`ch01` `分词器` -> `tokenizer` & `ch02..04` docstrings tightened) |
| `RT-03` | `c_4f14a70883608f87` | `ch05..ch09/student` (`12` tasks) + `ch09` public API | `3 P0, 3 P1, 3 P2` | **`0 P0 / 0 P1`** (all `12/12` tasks blind-solved with explicit fixtures & specs) |
| `RT-04` | `c_cb9047d347f0ca38` | `ch10..ch14/student` (`13` tasks) blind-solve & `--param` parity | `6 P0, 6 P1, 4 P2` | **`0 P0 / 0 P1`** (all `13/13` tasks blind-solved with explicit fixtures & RNG/tie specs) |
| `RT-05` | `c_de8c64cbdefd34f2` | `ch15..ch19/student` (`10` tasks) + `appendix_c/verify_gate3.py` | `0 P0, 3 P1, 2 P2` | **`0 P0 / 0 P1`** (`10/10` canonical `_run_e*` schema parity + periodic Hann & fixture specs) |
| `RT-06` | `c_b43a613fec23f1df` | `ch00,02..06` audio `--lang` & `ch00,03,05` `--custom-*` | `0 P0, 0 P1, 2 P2` | **`0 P0 / 0 P1`** (`ch05` `ref_overlap_0db.wav` calibrated to exact `0.0 dB` RMS SIR) |
| `RT-07` | `c_126ae1c5b55f0ef7` | `ch07..12` audio `--lang`, renames & `ch12` `--custom-*` | `0 P0, 0 P1, 1 P2` | **`0 P0 / 0 P1`** |
| `RT-08` | `c_cc4bf1df5e2e6603` | `ch13,15..19` audio `--lang`, renames & `ch13,15` `--custom-*` | `0 P0, 0 P1, 1 P2` | **`0 P0 / 0 P1`** |
| `RT-09` | `c_cf61c6afb414e7ba` | `HB-07` ZH & EN beginner capstone guide & `TestCapstone` | `0 P0, 0 P1, 2 P2` | **`0 P0 / 0 P1`** (`phantom_rollback` import guard hoisted above third-party imports in `§2.2`) |
| `RT-10` | `c_3d0173b69ae8c234` | Docs, skills, `site{,_en}/` search & mutation testing (`M1`–`M6`) | `0 P0, 3 P1, 2 P2` | **`0 P0 / 0 P1`** (`M1, M5a, M6` + 23-runner & 48-task parity tests hardened; `STUDENT_TASKS` indexed) |
| **Total** | **10 Independent Audits** | **Full Phase 4 Surface** | **`9 P0, 21 P1, 24 P2`** | **`0 P0 / 0 P1` (100% Closed)** |

*(Note: Three earlier read-only subagent launches `c_e0d824a90738662a`, `c_516e77ce02766c02`, and `c_32ff2ec3708abecd` hit subagent shell-flag policy blocks, were left untouched per supervisor policy, and were cleanly superseded by `c_cb69496ca93f9aff` and `c_cb9047d347f0ca38`.)*

### 2.3 Wave 3 — Targeted Rework Subagents (`3/3 COMPLETED` + Coordinator Hardening)

| Rework Slot | Subagent ID | Rework Scope | Verification |
| :--- | :--- | :--- | :---: |
| `RW-01` | `c_caa83d660fc41fb9` | `ch02..ch09/student` blind-solve fixture & docstring closure (`RT-02`, `RT-03`) | `20/20` blind-solve PASS |
| `RW-02` | `c_48e0493e47c1aa50` | `ch10..ch14/student` blind-solve fixture, RNG order & formula closure (`RT-04`) | `13/13` blind-solve PASS |
| `RW-03` | `c_477a69146aaa1f2c` | `ch15..ch19/student` canonical `_run_e*` schema parity + blind-solve closure (`RT-05`) | `10/10` blind-solve & parity PASS |
| `Coordinator` | `Self` | `cli_runner.py` + `ch09/14/15/16` exit codes (`RT-01`), `ch01` `tokenizer` (`RT-02`), `ch05` `0.0 dB` SIR (`RT-06`), `HB-07 §2.2` import order (`RT-09`), `HB-05` `STUDENT_TASKS` + `tests/test_{student_stubs,phase4_regressions}.py` (`RT-10`), Part-2 figure provenance & `site{,_en}/` rebuild | `732/732` host `unittest` PASS |

---

## 3. Host Verification Matrix & Exact Exit Codes

All commands below were executed on the Mac host (`/Users/francis7999/code/github_repos/omni-language-model-tutorial`) using `PYTHONPATH=.:.venv/lib/python3.13/site-packages python3`:

| Verification Gate | Command | Key Metrics / Output | Exit Code |
| :--- | :--- | :--- | :---: |
| Phase 4 New Test Suites | `python3 -m unittest -v tests.test_student_stubs tests.test_phase4_regressions` | `Ran 17 tests in 11.147s — OK` (`8` student stub tests + `9` Phase 4 regression tests) | `0` |
| Full Repository Unit Test Suite | `python3 -m unittest discover -s tests` | `Ran 732 tests in 114.925s — OK` (`715` baseline + `17` new) | `0` |
| Cryptographic Evidence Line Locks | `python3 scripts/relocate_evidence_lines.py --check` | `status=ok relocated=0 unchanged=1131 errors=0` (`863` paper + `176` catalog + `92` claim) | `0` |
| Offline Evidence Consistency | `python3 scripts/review_evidence.py --check` | `offline_consistency=ok`, `upstreams=251`, `indexed_titles=892` | `0` |
| Exercise Catalog & Trace Callbacks | `python3 scripts/check_exercise_catalog.py --run` | `338 textbook IDs, 338 CLI keys, 548 equations, 676 trace callbacks` | `0` |
| Independent Numerical Oracles | `python3 scripts/review_exercises.py --verify` & `--transfer` | `"failures": []` across all verified & transfer exercise checks | `0` |
| Canonical Audio Inventory | `python3 scripts/audit_audio_inventory.py` | `18` manifests, `112` synthetic + `9` recorded = `121` WAVs, `36` shared gain groups | `0` |
| Duplex Replay Audit | `python3 scripts/replay_duplex.py --check reports/replay_duplex.json` | `10 WAVs and 20 recorded renders match` | `0` |
| Portable Figure & Report Provenance | `python3 scripts/portable_figure_report_checks.py` | `169/169` ZH PNGs, `169/169` EN PNGs, `99/99` JSON reports, `2,927` SHA-256 digests verified | `0` |
| Strict Figure Layout Audit | `python3 scripts/audit_figure_layout.py --fail-on-error --strict-font-floor --strict-crowding` | `audited=[zh=169, en=169] errors=0 warnings=0` | `0` |
| Bilingual Triage & Structural Parity | `python3 scripts/bilingual_triage.py` & `python3 scripts/review_bilingual.py` | `209` sections, `709` equations (`548` tagged), `516` tables aligned | `0` |
| Bilingual Glossary, Anchors & Lang Bars | `sync_glossary.py --check`, `chapter_anchors.py --check`, `language_bars.py --check` | `151 ZH / 151 EN (0 CJK)`, `105-row` Ch20 parity, `84` language bars verified | `0` |
| Strict Editorial Style Lint | `python3 scripts/style_lint.py --strict codes/chapters/ch00/research/*.md codes/chapters/ch00/research_en/*.md docs/*.md` | `0` HARD errors across all handbooks & docs (`HB-07` ZH/EN & `HB-05` ZH/EN `0` hard / `0` soft) | `0` |
| Interactive Browser Labs Audit | `node assets/readme/lab/export-labs.mjs --check` | `All 6 interactive browser labs passed: 0 CDN, 0 autoplay, 0 EN CJK leaks` | `0` |
| Static Sites, Search & Link Staging | `build_site.py`, `build_site_en.py`, `stage_pages.py --check` | `site/` (`d0a53014b2bf`), `site_en/` (`999a020d6beb`), `14,594` local links verified | `0` |
| Git Whitespace & Conflict Hygiene | `git diff --check` | Clean (`0` trailing whitespace / EOF blank-line / merge-marker issues) | `0` |
| Protected Files Check | `git status --short -- dist/ tmp/ reports/carbon_revision_progress.md codes/chapters/*/audio/*.wav codes/chapters/*/core/ codes/chapters/ch00/io_contracts.py` | Empty (`0` protected files touched) | `0` |
| Full Repo Quality Gate (ZH & EN) | `python3 scripts/quality_check.py` & `python3 scripts/quality_check_en.py` | **Expected `rc=1` (1 issue each)**: sole `[FAIL]` is stale `dist/*.pdf` `SourceDigest` (PDF rebuild explicitly deferred to Phase 5); all code, text, audio, figure, site & search checks passed | `1` *(expected)* |

---

## 4. Handoff Notes for Phase 5 (Final Release, PDF Rebuild & End-to-End Gate Closure)

1. **`dist/*.pdf` Authoritative Rebuild**: Running the Phase 5 bilingual PDF build pipeline will refresh `SourceDigest` in `dist/omni-language-model-tutorial.pdf` and `dist/omni-language-model-tutorial-en.pdf`, turning the single remaining expected `[FAIL]` in `scripts/quality_check.py` and `scripts/quality_check_en.py` green (`rc=0`).
2. **Working Tree State**: Left uncommitted on `carbon/beginner-revision` (`HEAD = 140cc60`) per supervisor instructions, ready for inspection or Phase 5 continuation.

---

## 5. 监工独立验收附注（宿主环境，2026-12-20 13:17–14:35 CST）

> 本节由总负责人追加，不是 Carbon 自报；记录独立复跑、监工发现的真实回归、返工验证与条件验收边界。

- **基线与保护边界**：施工前 `HEAD=140cc60`、工作区干净；Carbon 完成后仍未 commit/切分支。最终 `git status --porcelain -uall`：**137 tracked modified + 43 untracked = 180 changed files**（untracked 含20章×2=40个学生源文件、Phase4报告与2个新测试）；`git diff --shortstat` 为 `137 files changed, 5287 insertions(+), 495 deletions(-)`，加新文件总规模由提交记录为准。`__pycache__` 不入状态；`dist/`、`tmp/`、监工台账、`chapters{,_en}/`、既有 `core/`、`io_contracts.py`、121个规范音频 WAV 均无修改；`git diff --check` 最终 **rc=0**。
- **并发/红队实见**：Carbon 原生界面在13:38实际显示 Running tasks in parallel 智能体1–10（首屏截断只显示前7，监工滚动后确认8–10），对应 Wave1 CLI/四片学生模板/三片音频/HB‑07/QA文档；随后实际显示 Wave2 QA/教学/契约审阅及 Wave3修补活动。终报登记 Wave1 10/10、Wave2 10/10共定位 9 P0/21 P1/24 P2并逐项闭合为0 P0/0 P1、Wave3 3/3；这是Carbon证据表，监工独立确认其结果面（功能、测试、生成物、边界）而非替代逐项人工同行评审。审批仅针对远端派生 `phase4_redteam_repo` 的只读学生任务/参数及实验阈值探测，以及原始终端红队权限，监工核对后放行；未改宿主/原始资产，未换模型。
- **监工实际发现并追返的真实回归**（不是Carbon先报）：
  1. 初次宿主落盘约140项时，新版专项15/15绿、实际 `--check-student` 未填返回 rc=1/INCOMPLETE 无Traceback；但监工全量 **Ran 730 / FAILED 1**：共享 `cli_runner.py` 成为若干报告 `generator_inputs`，修改后 fig57/61/69/87/160 等摘要过期。Carbon 查看 `make_quant_part2.py`/`make_figures_en.py` 后用权威入口重建：5 JSON + 中英各5 PNG，监工复测 `portable_figure_report_checks.py`最终rc=0（169+169 PNG、99 JSON、2927 SHA-256全过）。
  2. 图重建后监工全量 **Ran 732 tests in 110.456s FAILED（2 failures）**：双语 `site/search_index.js` 的 `site_digest mismatch (stale/tampered)` 稳定复现；并 `git diff --check` 抓出 `docs/audio-listening.md:108`、`docs/learning-path.md:72` 新EOF空行。Carbon在14:23重建 `site`/`site_en` 搜索与页面、14:24清理两文件；监工隔离搜索测试转OK、`git diff --check`转rc0。
- **最终树独立全量**：监工宿主 `.venv/bin/python -m unittest discover -s tests -q`：**`Ran 732 tests in 130.250s — OK`，rc=0**（Phase3基线715 + Phase4新17；专项最终独立 `Ran 17 tests in 8.601s — OK`）。Carbon宿主报114.925s与本机130.250s仅运行环境差，数量732一致。最终未删弱旧测试；独立枚举20章 `STUDENT_TASKS`共48项（各章2–3）；实际CLI默认ref、student未完成诊断、`--help`新选项均抽测正常。新版测试族含8个学生模板契约/抗泄漏测试+9个回归方法。
- **独立门禁最终树**：`relocate_evidence_lines.py --check` **1,131 unchanged/0 errors**；`portable_figure_report_checks.py` **rc=0**；`sync_glossary.py --check`151+151/0 CJK/Ch20 §20.3 105行；双语 `export_portable.py --check`均OK；全量732含audit布局0溢出重叠、音频/真实人声/学生测试。`quality_check.py`与`quality_check_en.py`最终均 **rc=1 且各自唯一issue**为旧双语 `dist/*.pdf` `PDF input source digest is stale`，全部其他检查通过。全仓 `run_portable_ci.py`未在Carbon完工后由监工重新跑完整一遍，但各组成与双语质量门禁已独立实测；复跑至rc=0仍属Phase5。
- **验收结论**：Phase4 的双模学生旁路、48道真填空、23个入口退出码、18/18音频双语/参数化与共享增益、旧函数兼类别名、HB‑07另存导入实战、中英文档/技能/站点/搜索/图溯源达到**阶段条件验收**。监工据此提交 Phase4 条件验收检查点；全仓 CI 真绿、双语PDF重印、最终全量红队终审仍未完成，留待Phase5，不将本检查点视作总目标完成。
