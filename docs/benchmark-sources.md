# 按原表核对七组评测矩阵

[English](#english)

[2026-12-25 版快照](../reports/snapshots/2026-12.json)保留各来源原始测量值，[独立摘录](../reports/benchmark_sources.json)按版本、子表、模型、原表行名和列名给出复核依据。读者引用数字时先看 `review`、`reviewed_metric`、`reviewed_value` 和 `locator`。快照的 `metric` 与 `value` 用于追溯旧记录。两套值保留在同一行，原始路径仍能定位。

> **v3.0 语料与基准权威源分工**：现行全书语料与基准完整注册表已升级为 [`schema/datasets_benchmarks_ssot.json`](../schema/datasets_benchmarks_ssot.json)（**144 项有效语料 + 125 项有效基准 + `B46` 撤稿墓碑 = 269 项有效条目**，正文对应 **Vol.5 第 29～34 章**与 `HB-06`），由 Guard `N-02`（`scripts/sync_counts_ssot.py --check`）强制守卫；下方 [`reports/catalog_readings.tsv`](../reports/catalog_readings.tsv) 为早期 `88 语料 + 88 基准` 逐行核读历史基线，二者分工互补、不得混算总数。

在仓库根目录运行以下命令。命令仅读取本地资料，导出时请选择新的文件名。

```bash
.venv/bin/python scripts/benchmark_evidence.py
.venv/bin/python scripts/benchmark_evidence.py --tsv observations.tsv
.venv/bin/python scripts/benchmark_evidence.py --pointer /sota_matrices/matrix_1_open_asr_leaderboard/entries/0/avg_wer_pct
```

## 查阅语料和基准登记

用 `.venv/bin/python scripts/review_benchmark_cells.py --catalog D11` 查阅历史核读基线中的语料规模，换成 `B46` 可查投稿与撤稿状态。历史核读[登记表](../reports/catalog_readings.tsv)保留早期 88 个数据集（`D01–D88`）和 88 项基准（`B01–B88`）的中英文位置、来源与实际核查范围；查阅现行 v3.0 全量 **269 项有效语料与基准（144 语料 + 125 有效基准 + `B46` 撤稿墓碑）**请直接检索 [`schema/datasets_benchmarks_ssot.json`](../schema/datasets_benchmarks_ssot.json) 与正文第 29～34 章（`Ch29–34`）。每条记录只支持 `finding` 列所述范围。核对一种语言的时数无法确认整行许可、测试集交叠或实际下载情况。双语行或登记内容变更时，重新阅读所引材料后再更新摘要。

## 合并两轮核查

运行 `.venv/bin/python scripts/review_benchmark_cells.py --tsv reviewed.tsv` 将[补核记录](../reports/benchmark_followup.tsv)按快照路径与首轮摘录配对。可用 `evidence_set` 区分两轮。首轮留下的 150 个协议线索与 237 个空值都已逐格记录。补核的 387 格中，145 格数字相同（`same_number`），47 格有单独观测（`separate_observation`），1 格仅确认标称值（`nominal`）。数字相同也要对照报告版本、测试划分和推理预算。

其余 194 格保持空值。其中 103 格在所引原表未列出（`not_listed`），65 格未能匹配（`unmatched`），18 格来源未给出值（`source_missing`），5 格不适用（`not_applicable`），3 格属元数据（`metadata`）。例如，不能把其他任务的 54.1% 记到 WorldSense。FocalCodec 的训练说明写标称 50 Hz，表 1 给出的值为 50.5。两者均可由 `note` 和 `locator` 回查。

## 首轮字段的证据范围

2026-12-25 复核覆盖 57 份资料的 204 个表内模型行（此前纠偏与增补值已并入 2026-12-25 快照基线）。分母包含参数、测试条件、空值及部分元数据。共 1,211 个字段，其中 824 个已有原始出处定位。自动检查能发现转录和口径漂移，未复跑上游实验。

| 字段状态 | 数量 | 怎样解读 |
|---|---:|---|
| `table_checked` | 784 | 数值与标明的来源一致。单位换算见原表列名。 |
| `corrected_context` | 37 | 原值能定位，但原测试集、硬件或指标名称需要修正。 |
| `source_missing` | 3 | 原表以横线注明缺值。 |
| `protocol_only` | 150 | 仅有协议或来源线索，尚未确认该项。 |
| `missing` | 237 | 快照留空，无法从首轮原表摘录判断缺值原因。 |

| 矩阵 | 有独立定位 / 全部字段 | 阅读时先查 |
|---|---:|---|
| 1 语音识别 | 146 / 153 | 数据集组成、发布日期、测吞吐的设备和批量 |
| 2 语音合成 | 148 / 250 | 测试集、参考音频、提示策略和评分面板 |
| 3 音频编解码 | 162 / 226 | 码本数、采样率、码率、带宽与测试语种 |
| 4 音频理解 | 54 / 165 | 测试划分、推理模式和评委 |
| 5 全双工与语音助手 | 114 / 156 | 事件分母、版本、时间单位和测试检查点 |
| 6 多模态与长音频 | 13 / 71 | 视频长度、音轨、字幕和单工模式 |
| 7 视频配音、音乐与分离 | 187 / 190 | 采样预算、声学评测条件、主观面板 |

## 容易误读的地方

- [Open ASR 表 3](https://arxiv.org/html/2510.06961v1)中 Granite Speech 3.3 8B 的 WER 与 RTFx 是 5.74% 和 145.42×，Phi 4 Multimodal Instruct 是 6.02% 和 151.1×。该表不列 Whisper-large-v3-turbo。`legacy_asr_points()` 只提取快照与表 3 的六个同表配对值。
- [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf)的 2026-06-26 表列出 7 项，合计 39.12，除以 7 后四舍五入为 5.59%。少了 TED-LIUM，不能填入经典八集。[12 月榜单的公开分集表](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)有另一套七集，Qwen 的七集和九集均值分别为 5.75% 和 6.15%，单卡 H200 的 836× 汇总七个公开集。[Granite 报告表 3 和表 6](https://arxiv.org/html/2609.20104v1)的 5.72% 和 13,715× 来自两个实验。后者使用 H100、批量 128。不要把该速度移给多语版。
- [Qwen3-ASR 表 3](https://arxiv.org/html/2601.21337v1#S4.T3)的 MLS-en 一行中，1.7B、0.6B 和 Whisper-large-v3 的 WER 分别为 4.58%、6.00%、4.87%。中文四集的六条基线来自 [FireRedASR 表 2](https://arxiv.org/html/2501.14350v1#S3.T2)。[FireRedASR2S 表 2](https://arxiv.org/html/2603.10420v1)另报新模型的四集均值。
- [Fish Audio S2 表 3](https://arxiv.org/html/2603.08823v1#S6.T3)的 36 个摘录值属于 CV3-Eval 多语克隆。快照路径中的 MiniMax 旧名只用于定位。MiniMax 套件在表 2。[EmergentTTS-Eval v1 表 1](https://arxiv.org/html/2505.23009v1)的强提示 Alloy 情感胜率为 59.17%。Sesame1B 的情感和总体胜率分别为 7.32% 与 15.96%。这里的胜率来自自动评审。
- 以 [Qwen3-TTS 表 4](https://arxiv.org/html/2601.15621v1#S4.T4)配对读取 PESQ-WB 与 PESQ-NB，X-Codec2 和 XY-Tokenizer 的窄带值分别为 3.04 和 3.00。另一个 [MOSS 报告表 2](https://arxiv.org/pdf/2602.10934v1)对 XY-Tokenizer 报出 3.10，其对应宽带值为 2.50，不能与前表的 2.41 拼接。[MingTok 表 2](https://arxiv.org/html/2511.05516v1)列头仅写 PESQ，复核字段不附加带宽标记。
- [VoiceChat 表 1](https://arxiv.org/html/2609.21967v1)的平滑轮转 TOR 为 81.5%，转换为比率保留 0.815。[PersonaPlex 表 2](https://arxiv.org/html/2602.06053v1#S3.T2)与该文表 6 的检查点不同。[FDB-v3 表 2](https://arxiv.org/html/2604.04847v1#S4.T2)给出 Ultravox 的接话率 96.0%，旧快照留空。
- [MiniCPM-o 4.5 表 7](https://arxiv.org/html/2604.27393v1)的 84.7 只适用于单工、短视频、带音频条件。[YuE2 表 1](https://arxiv.org/html/2609.33757v1#S4.T1)在同一组 192 条提示上分别报告单次与八选一，二者不可合并排名。[AudioX v3 表 3](https://arxiv.org/html/2503.10522v3)的四个数是 VGGSound 的消融结果，不能套用相邻行的 Kling 协议。

## 更新摘录

新增证据时，按指定报告原表读取数值，记录版本、表号、行列、单位和限制。同名模型在不同报告中的结果可能不同，所以每条记录只管指定字段。对照原值有差异时，在 `historical` 中单独登记冻结值，包括明确的 `null`。原表填横线时在 `values` 里保留 `null`，不以零代替。模型卡可能更新，须结合版本说明和复核日期回查。若协议或快照变化，应重新核对受影响的原表和样例，再更新版本及摘要。摘要只用于发现文件变化。

## English

Use `.venv/bin/python scripts/review_benchmark_cells.py --catalog D11` or replace the identifier with `B46`. Keep the historical [catalog readings](../reports/catalog_readings.tsv) (88 datasets `D01–D88` and 88 benchmarks `B01–B88` with primary-source findings) clearly distinct from the active v3.0 single source of truth [`schema/datasets_benchmarks_ssot.json`](../schema/datasets_benchmarks_ssot.json) (**144 active corpora + 125 active benchmarks + `B46` retracted tombstone = 269 active entries**, covered in Vol.5 `Ch29–34` and `HB-06`). Each check covers the recorded finding only. Confirm license conditions and evaluation protocols separately.

Run the commands above to audit the frozen snapshot, export the queue, or inspect a JSON pointer. The original eight TSV columns preserve the snapshot value and its location. Read `reviewed_metric`, `reviewed_value`, `checked_on` and `note` alongside the source URL and locator.

Of 1,211 fields, 824 have source-specific evidence (`table_checked=784`, `corrected_context=37`, and `source_missing=3` explicit dashes). The [second reading](../reports/benchmark_followup.tsv) covers the remaining 387 fields (`protocol_only=150` and `missing=237`); run `.venv/bin/python scripts/review_benchmark_cells.py --tsv reviewed.tsv` for both rounds.

Filter by `evidence_set`. The follow-up records 145 numeric matches (`same_number`), 47 separate observations (`separate_observation`), and 1 nominal rate (`nominal`), while 194 cells stay null (103 `not_listed`, 65 `unmatched`, 18 `source_missing`, 5 `not_applicable`, and 3 `metadata`). Identical numbers do not establish equivalent protocols. A null reviewed value can mean a dash in the paper or an unresolved field. Check the status before interpreting it.

Use `legacy_asr_points()` for the six paired WER and RTFx results from [Open ASR Table 3](https://arxiv.org/html/2510.06961v1). The list includes the Instruct checkpoint of Phi 4 Multimodal. The Turbo variant of Whisper is absent from that table.

The [June Qwen card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) reports 5.59% over seven columns excluding TED-LIUM. The [December leaderboard](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) uses a different seven-set pool for throughput and adds two hidden sets for the nine-set WER. [Granite Table 6](https://arxiv.org/html/2609.20104v1) uses an H100 with batch size 128.

[Fish Audio S2 Table 3](https://arxiv.org/html/2603.08823v1#S6.T3) measures CV3-Eval. The old MiniMax key identifies the archived location only. Never infer comparability from model names or combine independent panels, budgets, splits, hardware or checkpoints. The script does not rank models.
