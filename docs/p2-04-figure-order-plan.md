# P2-04 五组定量图阅读顺序倒置修复清单（只读扫描基线：`HEAD 4a7dca7`）

> **状态**：仅完成全书只读扫描与联动影响面盘点，**尚未改动任何图号、正文、脚本、JSON 报告或 PNG 文件**。待确认执行分工后按第 4 节两阶段无冲突步骤落盘。

## 1. 总览：现状顺序 → 建议顺序与核心联动矩阵

说明：任务单中的 `ch10` 与 `ch12` 对应章节重排（`b8e6827` 消除 `10a`）前的旧章号，现分别位于 **`09_data-engineering-and-multimodal-pretraining.md`**（且 `10_sft-preference-and-audio-rl.md` 有 4 处跨章引用）与 **`13_streaming-serving-edge.md`**。其中第 5 组为 **`63 → 61 → 62` 三图倒置**，若仅二元互换 `63 ↔ 61` 会留下 `61 → 63 → 62` 次生倒置，必须做**三元轮换（`old 63 → new 61`、`old 61 → new 62`、`old 62 → new 63`）**。

| 组别 | 实际章节文件（旧章号） | 现状正文出现顺序（行号 ZH / EN） | 建议顺序（严格单调递增） | 图号置换方案（固定图位、仅换编号） | JSON 报告重命名 | `_REPORT_ORACLES` 函数 | 额外 CI / 守卫陷阱 |
|---|---|---|---|---|---|---|---|
| **1** | `03_neural-codecs-tokenizers.md` (`ch03`) | `fig14 (222/223)` → `fig15 (319/318)` → **`fig17 (418/416)`** → **`fig16 (463/461)`** → `fig18` → `fig19` | `14 → 15 → 16 → 17 → 18 → 19` | `old 17` (`mimi_three_bitrates`) ↔ `old 16` (`codec_bitrate_pesq_pareto`) | `ch03/reports/figure16_*.json` ↔ `figure17_*.json` | 无独立 `_oracle_fig16/17`；需互换 `FIGURE_CONTRACTS` 与 `_REPORT_NUMERIC_SCHEMA_TEXT[16,17]` | **`quant_style.py`、`test_pedagogical_guardrails.py`、`test_quant_style.py` 中 RGB 豁免前缀 `"fig17_"` 须同步改为 `"fig16_"`** |
| **2** | `05_asr-translation-speaker.md` (`ch05`) | `fig25 (196/198)` → **`fig27 (259/261)`** → **`fig26 (308/310)`** → `fig28` → `fig29` | `25 → 26 → 27 → 28 → 29` | `old 27` (`open_asr_frontier`) ↔ `old 26` (`rnnt_streaming_latency`) | `ch05/reports/figure26_*.json` ↔ `figure27_*.json` | **`_oracle_fig26` → `_oracle_fig27`**（校验 `joiner_steps_at_30s`），并互换契约与 schema `[26,27]` | `00_overview.md:74` 的“配图 27 张”是数量而非图号，勿误改 |
| **3** | `08_music-sfx-av-generation.md` (`ch08`) | **`fig41 (129/127)`** → **`fig40 (153/151)`** → `fig42 (245/243)` → `fig43` → `fig44` | `40 → 41 → 42 → 43 → 44` | `old 41` (`dual_cfg_pareto`) ↔ `old 40` (`otcfm_vs_curved_dit`) | `ch08/reports/figure40_*.json` ↔ `figure41_*.json` | **`_oracle_fig40` → `_oracle_fig41`**（校验 `ot_4step_endpoint` / `repa_speedup_x`），并互换契约与 schema `[40,41]` | **`test_pedagogical_guardrails.py:108` 热力图白名单 `"fig41_"`（`contourf` 等高面）须同步改为 `"fig40_"`** |
| **4** | `09_data-engineering-and-multimodal-pretraining.md` (原 `10a` / 任务单 `ch10`) + `10_sft-*` 跨章引用 | **`fig55 (321/329)`** → **`fig54 (627/631)`** | `54 → 55` | `old 55` (`emilia_data_funnel`) ↔ `old 54` (`multistage_curriculum_mix`) | `ch09/reports/figure54_*.json` ↔ `figure55_*.json` | 无独立 `_oracle_fig54/55`；需互换 `FIGURE_CONTRACTS` 与 `_REPORT_NUMERIC_SCHEMA_TEXT[54,55]` | **第 10 章中英各有 4 行跨章引用 `第 9 章图 54 / 图 55` 必须同步互换** |
| **5** | `13_streaming-serving-edge.md` (原 `ch12`) | `fig59 (107/117)` → `fig60 (270/282)` → **`fig63 (439/457)`** → **`fig61 (524/546)`** → **`fig62 (554/576)`** → `fig64` | `59 → 60 → 61 → 62 → 63 → 64` | **三元轮换**：`old 63` (`hetero_quant_tmimi`) → **`new 61`**；`old 61` (`fewstep_distill_nfe`) → **`new 62`**；`old 62` (`dynamic_token_pruning`) → **`new 63`** | `ch13/reports/figure{63→61, 61→62, 62→63}_*.json` | **`_oracle_fig61` → `_oracle_fig62`**（校验 `nfe_grid` / `rtf_grid`），并三元轮换契约与 schema `[61,62,63]` | 文件名中间的 `_ch12_` 历史茎建议保留（仅换前缀 `fig61/62/63`），避免无谓扩散 |

> **零内部硬编码核实**：`scripts/make_quant_part1.py`、`scripts/make_quant_part2.py` 绘图标题/图注内部**均不含** `"图 16..63"` 或 `"Fig. 16..63"` 字样，`scripts/figure_en_translations.json` 的 `figure_overrides` 也对这 11 张图**零命中**。但每张 PNG 的 `tEXt` 元数据嵌入了 `FigureFilename`、`NumericalReport`、`NumericalReportDigest` 与 `SourceScriptSHA256`，因此改名后**必须重跑 `make_quant_part1.py`、`make_quant_part2.py` 与 `make_figures_en.py`** 刷新元数据校验和。

---

## 2. 逐组精确行号、受影响句子与脚本/报告/Oracle 明细

### 第 1 组：第 3 章 `03_neural-codecs-tokenizers.md`（`fig17` 在 `fig16` 之前）

- **现状与教学逻辑**：`§3.3.1` 讲完 Mimi 三档截断码率（式 `3-21`）紧接嵌入 `fig17_ch03_mimi_three_bitrates.png`（ZH `L418` / EN `L416`）；随后在 `§3.3.3` 八大里程碑编解码器总表后嵌入 `fig16_ch03_codec_bitrate_pesq_pareto.png`（ZH `L463` / EN `L461`）。图位与小节结构完全契合，应**保留图位不变、互换图号 `16 ↔ 17`**。
- **PNG 与 JSON 报告映射**：
  - `figures/fig17_ch03_mimi_three_bitrates.png`（及 `figures_en/`）→ `fig16_ch03_mimi_three_bitrates.png`
  - `figures/fig16_ch03_codec_bitrate_pesq_pareto.png`（及 `figures_en/`）→ `fig17_ch03_codec_bitrate_pesq_pareto.png`
  - `codes/chapters/ch03/reports/figure17_ch03_mimi_three_bitrates.json` → `figure16_ch03_mimi_three_bitrates.json`
  - `codes/chapters/ch03/reports/figure16_ch03_codec_bitrate_pesq_pareto.json` → `figure17_ch03_codec_bitrate_pesq_pareto.json`
- **双语正文受影响行号**：
  - `chapters/03_neural-codecs-tokenizers.md`：
    - `L43`（快速索引）：`图 99、图 16、图 17、图 80`（已按递增写成 `16、17`，互换后语义仍涵盖两图，无需改字面）
    - `L418`：`![图17 Mimi 三档截断码率...](../figures/fig17_ch03_mimi_three_bitrates.png)` → `![图16 ...](../figures/fig16_ch03_mimi_three_bitrates.png)`
    - `L420`：`**三步读懂图 17**：` → `**三步读懂图 16**：`
    - `L447`：`下表精炼呈现与图 16 帕累托前沿直接对应的...` → `...与图 17 帕累托前沿直接对应的...`
    - `L463`：`![图16 LibriSpeech test-clean ...](../figures/fig16_ch03_codec_bitrate_pesq_pareto.png)` → `![图17 ...](../figures/fig17_ch03_codec_bitrate_pesq_pareto.png)`
    - `L465`：`**三步读懂图 16**（记住左上角角标...` → `**三步读懂图 17**（记住左上角角标...`
  - `chapters_en/03_neural-codecs-tokenizers.md`：
    - `L44`（Quick Index）：`Fig. 99, Fig. 16, Fig. 17, Fig. 80`（保持不变）
    - `L416`：`![Figure 17: Quality, intelligibility...](../figures_en/fig17_ch03_mimi_three_bitrates.png)` → `Figure 16` + `fig16_ch03_mimi_three_bitrates.png`
    - `L418`：`**Three Steps to Read Figure 17**:` → `Figure 16`
    - `L445`：`Table 3-1 distills the **8 milestone codecs** forming Figure 16's Pareto frontier...` → `Figure 17's`
    - `L461`：`![Figure 16: LibriSpeech test-clean...](../figures_en/fig16_ch03_codec_bitrate_pesq_pareto.png)` → `Figure 17` + `fig17_ch03_codec_bitrate_pesq_pareto.png`
    - `L463`：`**Three Steps to Read Figure 16**...` → `Figure 17`
- **脚本 / Manifest / Oracle / 单测改动点**：
  1. `scripts/make_quant_part1.py`：`L168–169` `_CH_NUMS`（均为 `3`）、`L1657` `make_fig16()` ↔ `L1729` `make_fig17()`（函数名、输出 PNG 名、`_write_report` JSON 名、`L4190` 调度列表）。
  2. `scripts/book_manifest.json`：`L597–609` 互换 `id: 16` 与 `id: 17` 的 `stem`、`file`、`title`。
  3. `scripts/portable_figure_report_checks.py`：`L173–174` `FIGURE_CONTRACTS` 与 `_REPORT_NUMERIC_SCHEMA_TEXT[16]` / `[17]` 互换（`_REPORT_ORACLES` 无 `16/17`）。
  4. **RGB 调色板豁免联动（必改）**：`scripts/quant_style.py:569` `RGB_EXEMPT_QUANT_PREFIXES`、`tests/test_pedagogical_guardrails.py:7,164,184`、`tests/test_quant_style.py:595–596` 中的 `"fig17_"` 改为 `"fig16_"`。

---

### 第 2 组：第 5 章 `05_asr-translation-speaker.md`（`fig27` 在 `fig26` 之前）

- **现状与教学逻辑**：`§5.1.5` 开源 ASR 榜单选型与帕累托前沿嵌入 `fig27_ch05_open_asr_frontier.png`（ZH `L259` / EN `L261`），随后进入 `§5.2.1` 流式块延迟与 TDT 跳帧嵌入 `fig26_ch05_rnnt_streaming_latency.png`（ZH `L308` / EN `L310`）。固定图位、互换图号 `26 ↔ 27`。
- **PNG 与 JSON 报告映射**：
  - `figures/fig27_ch05_open_asr_frontier.png`（及 `figures_en/`）→ `fig26_ch05_open_asr_frontier.png`
  - `figures/fig26_ch05_rnnt_streaming_latency.png`（及 `figures_en/`）→ `fig27_ch05_rnnt_streaming_latency.png`
  - `codes/chapters/ch05/reports/figure27_ch05_open_asr_frontier.json` → `figure26_ch05_open_asr_frontier.json`
  - `codes/chapters/ch05/reports/figure26_ch05_rnnt_streaming_latency.json` → `figure27_ch05_rnnt_streaming_latency.json`
- **双语正文受影响行号**：
  - `chapters/05_asr-translation-speaker.md`：
    - `L23`（快速索引 §5.1 行）：`图 144、图 25、图 104、图 27` → `图 26`
    - `L24`（快速索引 §5.2 行）：`图 26、图 28、图 105、图 80b` → `图 27`
    - `L236`：`...（对应表 5-2 与图 27）` → `图 26`
    - `L259`：`![图27 开源 ASR Legacy 8-Set ...](../figures/fig27_ch05_open_asr_frontier.png)` → `图26` + `fig26_ch05_open_asr_frontier.png`
    - `L261`：`**三步读懂图 27**（严格同口径对应 E05-05）：` → `图 26`
    - `L308`：`![图26 流式分块延迟与识别精度权衡...](../figures/fig26_ch05_rnnt_streaming_latency.png)` → `图27` + `fig27_ch05_rnnt_streaming_latency.png`
    - `L310`：`**三步读懂图 26**：` → `图 27`
    - `L864`（练习 `E05-05` 提示）：`画在图 27(b) 里就是右上边界上的点。` → `图 26(b)`
  - `chapters_en/05_asr-translation-speaker.md`：
    - `L23`：`Fig. 27` → `Fig. 26`；`L24`：`Fig. 26` → `Fig. 27`
    - `L238`：`Figure 27` → `Figure 26`
    - `L261`：`![Figure 27: Open ASR...](../figures_en/fig27_ch05_open_asr_frontier.png)` → `Figure 26` + `fig26_ch05_open_asr_frontier.png`
    - `L263`：`**Three-Step Guide to Figure 27**` → `Figure 26`
    - `L310`：`![Figure 26: Streaming chunk...](../figures_en/fig26_ch05_rnnt_streaming_latency.png)` → `Figure 27` + `fig27_ch05_rnnt_streaming_latency.png`
    - `L312`：`**Three-Step Guide to Figure 26**:` → `Figure 27`
    - `L866`（`E05-05`）：`Figure 27(b)` → `Figure 26(b)`
- **脚本 / Manifest / Oracle 改动点**：
  1. `scripts/make_quant_part1.py`：`L2499` `make_fig26()` ↔ `L2568` `make_fig27()` 及 `L4195` 调度列表。
  2. `scripts/book_manifest.json`：`L667–679` 互换 `id: 26` 与 `id: 27`。
  3. **`scripts/portable_figure_report_checks.py`（牵动 Oracle）**：`L695` `_oracle_fig26` 校验 `x_asr_chunk_eval` 与 `joiner_steps_at_30s`，必须改名为 **`_oracle_fig27`** 并在 `L1250` `_REPORT_ORACLES` 中由 `26: _oracle_fig26` 改为 `27: _oracle_fig27`；同时互换 `L183–184` `FIGURE_CONTRACTS` 与 `_REPORT_NUMERIC_SCHEMA_TEXT[26, 27]`。

---

### 第 3 组：第 8 章 `08_music-sfx-av-generation.md`（`fig41` 在 `fig40` 之前）

- **现状与方案选择**：在 `§8.1.3` 中，子节 `2` 先推完 OT-CFM 直线流并在句末前向提示“详见后文图 40(a)”（ZH `L117` / EN `L115`）；子节 `3` 先推 Dual-CFG 并立即嵌入 `fig41_ch08_dual_cfg_pareto.png`（ZH `L129` / EN `L127`），接着推完式 `(8-9)` REPA 表征对齐损失后，才在段末嵌入同时包含 `(a) OT-CFM` 与 `(b) REPA` 双子图的 `fig40_ch08_otcfm_vs_curved_dit.png`（ZH `L153` / EN `L151`）。因为 `(b)` 子图依赖 `L149` 的式 `(8-9)`，若把该图硬搬到 `L117` 会导致读者先看到未定义的 REPA；因此**保持两张图现有位置不动、互换图号 `40 ↔ 41`** 是最顺畅的方案（`00_overview.md` 中的范围写法 `图 40～44` / `Figs. 40–44` 天然不受影响）。
- **PNG 与 JSON 报告映射**：
  - `figures/fig41_ch08_dual_cfg_pareto.png`（及 `figures_en/`）→ `fig40_ch08_dual_cfg_pareto.png`
  - `figures/fig40_ch08_otcfm_vs_curved_dit.png`（及 `figures_en/`）→ `fig41_ch08_otcfm_vs_curved_dit.png`
  - `codes/chapters/ch08/reports/figure41_ch08_dual_cfg_pareto.json` → `figure40_ch08_dual_cfg_pareto.json`
  - `codes/chapters/ch08/reports/figure40_ch08_otcfm_vs_curved_dit.json` → `figure41_ch08_otcfm_vs_curved_dit.json`
- **双语正文受影响行号**：
  - `chapters/08_music-sfx-av-generation.md`：
    - `L25`（快速索引）：`图 113、图 41、图 40` → `图 113、图 40、图 41`
    - `L117`：`（详见后文图 40(a)）` → `图 41(a)`
    - `L129`：`![图41 Dual-CFG ...](../figures/fig41_ch08_dual_cfg_pareto.png)` → `图40` + `fig40_ch08_dual_cfg_pareto.png`
    - `L131`：`读**图 41** 时` → `读**图 40** 时`
    - `L153`：`![图40 二维向量场 OT-CFM ...](../figures/fig40_ch08_otcfm_vs_curved_dit.png)` → `图41` + `fig41_ch08_otcfm_vs_curved_dit.png`
    - `L155`：`读**图 40** 时` → `读**图 41** 时`
    - `L792`（`E08-03`）：`（呼应图 40(a)）` → `图 41(a)`
    - `L875`（`E08-05`）：`须参照图 41(a)` → `图 40(a)`
    - `L940`（`E08-07`）：`与图 40(b) 均从中间层引出` → `图 41(b)`
    - `L941`（`E08-07`）：`体现图 40(b) 示意曲线` → `图 41(b)`
  - `chapters_en/08_music-sfx-av-generation.md`：
    - `L25`：`Fig. 113, Fig. 41, Fig. 40` → `Fig. 113, Fig. 40, Fig. 41`
    - `L115`：`Figure 40(a)` → `Figure 41(a)`
    - `L127`：`![Figure 41: Dual-CFG...](../figures_en/fig41_ch08_dual_cfg_pareto.png)` → `Figure 40` + `fig40_ch08_dual_cfg_pareto.png`
    - `L129`：`Read **Figure 41**` → `Read **Figure 40**`
    - `L151`：`![Figure 40: 2D vector-field...](../figures_en/fig40_ch08_otcfm_vs_curved_dit.png)` → `Figure 41` + `fig41_ch08_otcfm_vs_curved_dit.png`
    - `L153`：`Read **Figure 40**` → `Read **Figure 41**`
    - `L793`（`E08-03`）：`Figure 40(a)` → `Figure 41(a)`
    - `L871`（`E08-05`）：`Figure 41(a)` → `Figure 40(a)`
    - `L923`、`L939`（`E08-07`）：`Figure 40(b)` → `Figure 41(b)`
- **脚本 / Manifest / Oracle / 单测改动点**：
  1. `scripts/make_quant_part1.py`：`L3742` `make_fig40()` ↔ `L3838` `make_fig41()` 及 `L4202` 调度列表。
  2. `scripts/book_manifest.json`：`L765–777` 互换 `id: 40` 与 `id: 41`。
  3. **`scripts/portable_figure_report_checks.py`（牵动 Oracle）**：`L750` `_oracle_fig40` 校验 `ot_4step_endpoint` 与 `repa_speedup_x`，须改名为 **`_oracle_fig41`** 并在 `L1253` `_REPORT_ORACLES` 改为 `41: _oracle_fig41`；互换 `L197–198` `FIGURE_CONTRACTS` 与 `_REPORT_NUMERIC_SCHEMA_TEXT[40, 41]`。
  4. **热力图白名单单测联动（必改）**：`tests/test_pedagogical_guardrails.py:7,108,164` `CONTINUOUS_HEATMAP_QUANT_PREFIXES` 中的 `"fig41_"`（对应 `dual_cfg_pareto` 的 `contourf` 等高面）须改为 `"fig40_"`。

---

### 第 4 组：第 9 章 `09_data-engineering-and-multimodal-pretraining.md`（原 `10a` / 任务单 `ch10`：`fig55` 在 `fig54` 之前）+ 第 10 章跨章引用

- **现状与跨章联动**：`09_data-engineering-and-multimodal-pretraining.md` 在 `§9.3.2` 野生音频清洗漏斗先嵌入 `fig55_ch11_emilia_data_funnel.png`（ZH `L321` / EN `L329`），在 `§9.5.3` 温度缩放混合与防遗忘回放再嵌入 `fig54_ch11_multistage_curriculum_mix.png`（ZH `L627` / EN `L631`）。此外，**`10_sft-preference-and-audio-rl.md`（中英各 4 处）显式跨章指向第 9 章的图 54 与图 55**，必须一并互换！（注：当前 `10_sft-*` 自身的定量图顺序为 `fig56 → fig57 → fig57b → fig58`，已严格单调递增；文件名中的 `_ch11_` 为历史茎，建议保留以减少无关扩散。）
- **PNG 与 JSON 报告映射**：
  - `figures/fig55_ch11_emilia_data_funnel.png`（及 `figures_en/`）→ `fig54_ch11_emilia_data_funnel.png`
  - `figures/fig54_ch11_multistage_curriculum_mix.png`（及 `figures_en/`）→ `fig55_ch11_multistage_curriculum_mix.png`
  - `codes/chapters/ch09/reports/figure55_ch11_emilia_data_funnel.json` → `figure54_ch11_emilia_data_funnel.json`
  - `codes/chapters/ch09/reports/figure54_ch11_multistage_curriculum_mix.json` → `figure55_ch11_multistage_curriculum_mix.json`
- **双语正文受影响行号（第 9 章 + 第 10 章）**：
  - `chapters/09_data-engineering-and-multimodal-pretraining.md`：
    - `L25`（快速索引 §9.2–9.3）：`图 55、图 148` → `图 54、图 148`
    - `L27`（快速索引 §9.5）：`图 122、图 54` → `图 122、图 55`
    - `L282`：`按图 55 与图 122 所示` → `按图 54 与图 122 所示`
    - `L321`：`![图55 Emilia-Pipe ...](../figures/fig55_ch11_emilia_data_funnel.png)` → `图54` + `fig54_ch11_emilia_data_funnel.png`
    - `L323`：`> **三步读图指南（图 55）**：` → `图 54`
    - `L627`：`![图54 温度缩放多域语料...](../figures/fig54_ch11_multistage_curriculum_mix.png)` → `图55` + `fig55_ch11_multistage_curriculum_mix.png`
    - `L629`：`> **三步读图指南（图 54）**：` → `图 55`
    - `L946`、`L950`、`L979`、`L980`（练习 `E09-07` 题干与解答）：4 处 `图 54` / `图 54(a)` / `图 54(b)` 全部改为 `图 55` / `图 55(a)` / `图 55(b)`
  - `chapters_en/09_data-engineering-and-multimodal-pretraining.md`：
    - `L33`：`Fig. 55` → `Fig. 54`；`L35`：`Fig. 54` → `Fig. 55`
    - `L329`：`![Figure 55 Six-stage...](../figures_en/fig55_ch11_emilia_data_funnel.png)` → `Figure 54` + `fig54_ch11_emilia_data_funnel.png`
    - `L331`：`Figure 55` → `Figure 54`
    - `L629`：`**Figure 54** plots...` → `**Figure 55**`
    - `L631`：`![Figure 54 Temperature-scaled...](../figures_en/fig54_ch11_multistage_curriculum_mix.png)` → `Figure 55` + `fig55_ch11_multistage_curriculum_mix.png`
    - `L633`：`Figure 54` → `Figure 55`
    - `L950`、`L954`、`L983`、`L984`（`E09-07`）：4 处 `Figure 54` / `54(a)` / `54(b)` → `Figure 55` / `55(a)` / `55(b)`
  - **跨章必改 `chapters/10_sft-preference-and-audio-rl.md`**：
    - `L143`：`**图示衔接（第 9 章图 54）**：...[第 9 章 §9.5.3 图 54]...`（同句 2 处 `图 54` → `图 55`）
    - `L157`：`（含图 55 存活率与噪声衰减曲线）` → `图 54`
    - `L168`：`[第 9 章 §9.3.2 图 55]` → `图 54`
    - `L1176`（`E10-04`）：`见第 9 章 E09-02 与图 55` → `图 54`
  - **跨章必改 `chapters_en/10_sft-preference-and-audio-rl.md`**：
    - `L143`：同句 2 处 `Figure 54` → `Figure 55`
    - `L157`、`L168`、`L1172`：3 处 `Figure 55` → `Figure 54`
- **脚本 / Manifest / Oracle / 单测改动点**：
  1. `scripts/make_quant_part2.py`：`L1330` `make_fig54()` ↔ `L1429` `make_fig55()` 及 `L5371` 调度列表。
  2. `scripts/book_manifest.json`：`L863–875` 互换 `id: 54` 与 `id: 55`。
  3. `scripts/portable_figure_report_checks.py`：`L211–212` `FIGURE_CONTRACTS` 与 `L1173–1185` `_REPORT_NUMERIC_SCHEMA_TEXT[54, 55]` 互换（`_REPORT_ORACLES` 无 `54/55`）。
  4. `tests/test_publication_regressions.py:376` 检查 `("fig54", "fig55", "fig122")` 集合存在性，互换后自动通过；`tests/test_codes_ch09.py:311` 方法名 `test_exact_consistency_with_ch11_fig54_physics` 仅含注释/函数名，可同步改名 `fig55` 保持可读性。

---

### 第 5 组：第 13 章 `13_streaming-serving-edge.md`（原 `ch12`：`fig63` 在 `fig61/62` 之前）

- **现状与三元轮换必要性**：本章定量图阅读顺序为 `fig59 (§13.1.3, L107) → fig60 (§13.2.2, L270) → fig63 (§13.3.4 异构量化, L439) → fig61 (§13.4.1 少步蒸馏, L524) → fig62 (§13.4.2 动态剪枝, L554) → fig64 (§13.5, L653)`。（注：当前 `12_voice-agent-engineering.md` 定量图为 `fig50 → fig51 → fig52 → fig53`，无倒置。）为使全章恢复 `59 → 60 → 61 → 62 → 63 → 64` 严格递增，采用**三元顺移轮换**：
  - `old fig63_ch12_hetero_quant_tmimi`（`§13.3.4`）→ **`new fig61_ch12_hetero_quant_tmimi`**
  - `old fig61_ch12_fewstep_distill_nfe`（`§13.4.1`）→ **`new fig62_ch12_fewstep_distill_nfe`**
  - `old fig62_ch12_dynamic_token_pruning`（`§13.4.2`）→ **`new fig63_ch12_dynamic_token_pruning`**
- **PNG 与 JSON 报告映射**：
  - `figures/fig63_ch12_hetero_quant_tmimi.png`（及 `figures_en/`）→ `fig61_ch12_hetero_quant_tmimi.png`
  - `figures/fig61_ch12_fewstep_distill_nfe.png`（及 `figures_en/`）→ `fig62_ch12_fewstep_distill_nfe.png`
  - `figures/fig62_ch12_dynamic_token_pruning.png`（及 `figures_en/`）→ `fig63_ch12_dynamic_token_pruning.png`
  - `codes/chapters/ch13/reports/figure63_ch12_hetero_quant_tmimi.json` → `figure61_ch12_hetero_quant_tmimi.json`
  - `codes/chapters/ch13/reports/figure61_ch12_fewstep_distill_nfe.json` → `figure62_ch12_fewstep_distill_nfe.json`
  - `codes/chapters/ch13/reports/figure62_ch12_dynamic_token_pruning.json` → `figure63_ch12_dynamic_token_pruning.json`
- **双语正文受影响行号**：
  - `chapters/13_streaming-serving-edge.md`：
    - `L26`（快速索引 §13.3）：`图 126、图 63` → `图 126、图 61`
    - `L27`（快速索引 §13.4–13.5）：`图 61、图 62、图 127、图 64` → `图 62、图 63、图 127、图 64`
    - `L439`：`![图63 三子系统异构量化消融...](../figures/fig63_ch12_hetero_quant_tmimi.png)` → `图61` + `fig61_ch12_hetero_quant_tmimi.png`
    - `L441`：`...三步读 **图 63**：` → `**图 61**`
    - `L524`：`![图61 少步流匹配蒸馏...](../figures/fig61_ch12_fewstep_distill_nfe.png)` → `图62` + `fig62_ch12_fewstep_distill_nfe.png`
    - `L526`：`...三步读 **图 61**：` → `**图 62**`
    - `L554`：`![图62 时间轴动态 token 剪枝...](../figures/fig62_ch12_dynamic_token_pruning.png)` → `图63` + `fig63_ch12_dynamic_token_pruning.png`
    - `L556`：`...三步读 **图 62**：` → `**图 63**`
  - `chapters_en/13_streaming-serving-edge.md`：
    - `L32`：`Fig. 126, Fig. 63` → `Fig. 126, Fig. 61`
    - `L33`：`Fig. 61, Fig. 62, Fig. 127, Fig. 64` → `Fig. 62, Fig. 63, Fig. 127, Fig. 64`
    - `L457`：`![Figure 63: Three-Subsystem...](../figures_en/fig63_ch12_hetero_quant_tmimi.png)` → `Figure 61` + `fig61_ch12_hetero_quant_tmimi.png`
    - `L459`：`Read **Figure 63**` → `**Figure 61**`
    - `L546`：`![Figure 61: Few-Step...](../figures_en/fig61_ch12_fewstep_distill_nfe.png)` → `Figure 62` + `fig62_ch12_fewstep_distill_nfe.png`
    - `L548`：`Read **Figure 61**` → `**Figure 62**`
    - `L576`：`![Figure 62: Temporal Dynamic...](../figures_en/fig62_ch12_dynamic_token_pruning.png)` → `Figure 63` + `fig63_ch12_dynamic_token_pruning.png`
    - `L578`：`Read **Figure 62**` → `**Figure 63**`
- **脚本 / Manifest / Oracle 改动点**：
  1. `scripts/make_quant_part2.py`：三元轮换 `L2144` `make_fig61`（→ `make_fig62`）、`L2231` `make_fig62`（→ `make_fig63`）、`L2326` `make_fig63`（→ `make_fig61`）及 `L5372` 调度列表。
  2. `scripts/book_manifest.json`：`L919–938` 三元轮换 `id: 61, 62, 63` 条目。
  3. **`scripts/portable_figure_report_checks.py`（牵动 Oracle）**：`L936` `_oracle_fig61` 校验少步蒸馏 `nfe_grid` / `rtf_grid` / `rtfx_grid`，须改名为 **`_oracle_fig62`** 并在 `L1264` `_REPORT_ORACLES` 由 `61: _oracle_fig61` 改为 `62: _oracle_fig62`；同时三元轮换 `L219–221` `FIGURE_CONTRACTS` 与 `L1215–1236` `_REPORT_NUMERIC_SCHEMA_TEXT[61, 62, 63]`。

---

## 3. 全书无误伤核查（不应触碰的匹配项与全书其余图序说明）

1. **勿误改项**：
   - `chapters/00_overview.md:74`（“新增推导配图 27 张”）：数字 `27` 为配图张数统计，非图 27。
   - `chapters/00_overview.md:249, 257` 与 `chapters_en/00_overview.md:253, 261`：导览总表写的是闭区间 `图 40～44`、`图 54～55`（`Figs. 40–44`、`Figs. 54–55`），章内互换后区间完全不变。
   - `codes/chapters/ch00/research*/*.md`、`README*.md`、`assets/readme/lab/*.html`：实测对上述 11 个图号零引用。
2. **全书其余 20 章顺带核查记录**（不在 P2-04 范围内，仅备查）：除上述 5 组外，其余各章内部主线定量图均单调递增；仅存在 3 张早期跨章迁入的定量图保留了原编号（`ch06` 迁入 `fig05_ch00_ctc_otcfm_toy.png`，`ch03` 迁入 `fig80_ch18_tonal_f0_collapse.png`，`ch05` 迁入 `fig80b_ch19_code_switching_mer.png`）。

---

## 4. 建议执行顺序（防覆盖两阶段操作）

1. **阶段 A（临时前缀防互踩）**：先把涉及置换的旧 `figures/fig*.png`、`figures_en/fig*.png`、`codes/chapters/*/reports/figure*.json` 统一加 `__tmp_` 前缀移开，再落到新文件名（清理旧残留，避免新旧双份文件并存导致 `book_manifest` 或目录扫描多出幽灵文件）。
2. **阶段 B（同步代码与双语正文）**：更新 `make_quant_part1.py`、`make_quant_part2.py`、`book_manifest.json`、`portable_figure_report_checks.py`、`quant_style.py`、`tests/test_pedagogical_guardrails.py`、`tests/test_quant_style.py` 及 6 对中英章节（`03, 05, 08, 09, 10, 13`）。
3. **阶段 C（重绘刷新 PNG `tEXt` 溯源摘要 + 全量门禁回归）**：
   - 依次执行 `make_quant_part1.py`、`make_quant_part2.py`、`make_figures_en.py`（刷新 PNG 内嵌 `FigureFilename` / `NumericalReportDigest` / `SourceScriptSHA256`）；
   - 运行 `portable_figure_report_checks.py`、`style_lint.py --strict`（中英）、`quality_check.py`（中英）及全量 `pytest`。
