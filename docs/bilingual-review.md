# 双语段落、公式与表格怎样复核

[English](#english)

先为每一节选一个可反驳的断言。例如第 6 章的更新若只改写当前键方向，是否就能保证正交方向的旧值不变？将另一键的旧值设为 5，衰减门设为 0.9。两个定向项在这个键上的投影都为零，全局衰减仍会让读数变成 4.5。

[逐节记录](../reports/bilingual_readings.json)为 26 篇主文档和 8 篇手册（共 34 篇文档）的 205 对二级节逐一列出两语标题、主张和边界。两语各自的行号、首见行内公式、量纲、条件和脚注位置从当前 Markdown 读取。首见位置仅指本节内首次匹配的表达式。围栏代码、标题和表格不参与段落配对，表格另按表头与数据行核对。

## 条件和方向怎样判读

[逐项核读表](../reports/bilingual_conditions.tsv)使用 `061d576` 的对照队列。可在该提交运行下方的 TSV 导出命令复查，`queue_index` 从表头之后的第 1 条开始计数。自动配对的原始行号保存在 `zh` 和 `en`，核读时实际找到的对应位置见 `read_at`。一侧为空时需查看邻段，不能仅凭空值认定漏译。

共读 1,912 条条件与方向提示。1,234 条在原位置相符，600 条重定位后相符，78 条存在差异。表中保留了核读时的判断与原因。`edited_lines` 列出提交 `5ea7cf3` 中相关的修改位置。74 条差异已据此修订。另有 2188 号双语说法相同，但两版均须按 $500\ln(1.2)$ 复算裁剪端点。

四条保留两版的详略差异。1909 号与 2991 号涉及许可说明，实际核对时查阅手册的同一条款。2397 号补充的相关研究不参与六样本计算。2721 号的预算比较仅取两版共同列出的 Nova 2.5。第 5 章英文第 554 行另补明 3.6 为施加 Softmax 前索引 4 的原始分数。

复核记录针对这两类线索，不能外推到每条数值和未配对段落。正文编辑会改变自动队列，后续版本请按段落内容重定位。

## 重放与读表

在仓库根目录执行。无参数运行只打印统计，加入 `--json` 输出完整记录。`--tsv` 可把逐项线索和建议位置导出到指定文件。

~~~sh
.venv/bin/python scripts/bilingual_triage.py
.venv/bin/python scripts/bilingual_triage.py --json --tsv review.tsv > review.json
.venv/bin/python -m unittest tests.test_bilingual_triage tests.test_bilingual_examples
~~~

每份文件的第 0 组是第一节前的导言，另有 205 个有标题的节。`sections` 包含每节两语的首见信息。`displays` 覆盖 439 对带编号显示式与 24 对其余显示式（正文共 443 处真实 `\tag` 显示式，总计 463 对）。`tables` 提供 272 对表的位置和行数，表头计一行，分隔线不计。每条线索都能回到对应的源文件和节。

1. 先读 `original` 队列的 `zh`、`en` 和原始标志。差异可能来自漏译，也可能只是前面多拆了一段。若数字顺序或题号在本节两侧都只出现一次，脚本会按先后顺序尝试重配，并保留原始和建议的两组行号。多条原始提示可以指向同一对重配位置。一个重配建议仍须核对主语及上下文。
2. 优先查 `direction` 的正负、量纲、比较方向和必要条件，再查 `condition` 的假设与例外、`numbers` 的数值差异、`unpaired` 的单边段落或单边表行。`format` 和 `realigned` 表示规范写法或调整对位后当前规则不再报警，仍要检查两边的结论是否等强。`additional` 队列另列原流程未报出的顺序变化。例如调换两个变量的负号或把两列阈值交换，值的集合可保持不变。
3. 当前去空白后仍不相同的异形显示式为 **1 对**（`chapters/10_voice-agent-engineering.md:139`，英文引用块对同一 TeX 表达式做了多行折排），已在 `display_differences` 中登记核算说明，并按中英文 TeX 原文的 SHA-256 对应。`display_note` 只统计其中曾触发词面警报的子集。一个公式变更时，原说明不能自动沿用。请先按两语上下文复算，再更新说明和指纹。等式文本相同仍需检查适用前提。

无参数执行通过表示节标题、公式说明和结构能与当前版本对齐。若要把任何原始词面警报都视为失败，使用 `scripts/review_bilingual.py --strict`。本工具不会把自动重配视作人工逐句校译，也不会代替一手文献核实。

## 高风险线索复看

下表按内容定位。基线 `8ef26cc` 的原始队列有 11 条显式数值符号差异与 14 条充要条件差异，包含两条显示式警报。表内的条数按原始提示计，同一个命题可能因错位被报两次。正负情感、正负样本等词语另归 `positive` 与 `negative`。

| `8ef26cc` 基线位置 | 条数 | 对照计算或例外 |
|---|---:|---|
| 第 3 章流式还原、第 6 章式 (6-28) | 2 | 中文上标负指数与英文 TeX 的指数均为 −16。单位键回读的旧值系数为 α(1−β)，两门等于 1 是完全覆写的一个例子。 |
| 第 6 章式 (6-6)、(6-25) | 2 | 同一帧内更粗层的偏移须严格更小。同帧同一步不能互读。均衡损失等式要求 f 与 P−f 正交。取 f=(0.5,0.5)、P=(0.72,0.28)，内积为零，两向量仍不同。 |
| 第 5 章式 (5-14)、E05-07 | 6 | 按 s 的符号分开找端点。两端导数非负要求 −1≤s≤2/(π−2)。当 s=−1，早期条件为 u 小于 2 arccos(0.7)/π，八等分内部七点中有四点满足。中文两步和英文分行位置不同。 |
| 第 7 章停顿比例、E07-08 | 2 | 比峰值低 18 dB 与相对峰值 −18 dB 同向，恰在边界的帧不计为停顿。跨域 WA 和 UA 变化分别是 100×(0.6970−0.9152)=−21.82 与 100×(0.7042−0.8875)=−18.33 个百分点。 |
| 第 9 章式 (9-18) | 1 | 两频点功率都为 4 时，两均值都为 4+ε，等于 1 的量是平坦度。有限正保护项使单峰比值仍为正。 |
| 第 14 章分层量化和声码器对照表 | 2 | 同收敛条件下 PESQ 变化为 3.16−3.21=−0.05，体积减幅约 58%。SI-SDR 由 41.54 变为 37.33 dB，损失幅度为 4.21 dB。 |
| 第 15 章帧移算例 | 2 | C−1 在 C=6 时为 5。代入得 91 ms，除以新增 80 ms 得 1.1375，误除以整窗 320 ms 只得 0.284375。 |
| 第 17 章式 (17-3) | 1 | 先验中心是目标帧。全零目标和单位方差使原点也满足 KL 归零条件。按近邻行号会误配到 NLL 退化段。 |
| 第 19 章两个差值算例 | 2 | 减负数与加正数等价。第一例 0.30×(−5+2)=−0.90，第二例第 5 帧的累积值为 2.6216。（注：该历史算例在后续版次已重构，仅对应 `8ef26cc` 基线核查。） |
| 附录 B 的二元奖励组 | 2 | 样本方差在组内全对或全错时为零，二者的概率之和写成 p 的 G 次方加 (1−p) 的 G 次方还需要独立同分布。原配对跨到了邻近练习。 |
| 附录 C 式 (23-60) | 2 | 两峰均正且两侧等权时，取 64 与 1 得缩放因子 8，峰值均为 8。若仅一侧峰值为零，不能用有限正数拉平。 |
| HB-05 第 11 章音频行 | 1 | 基频标准差从 33.57 降到 1.44 Hz，方差相对变化为 100×[(1.44/33.57)²−1]，约 −99.82%。（注：该历史算例在后续真实母源重构后已更新，仅对应 `8ef26cc` 基线核查。） |

复查旧版时用当前脚本读取旧版 Markdown，并重放旧版把行首负号、小数点当成列表符号的解析行为。日常复核无需兼容参数。

~~~sh
previous=$(mktemp -d)
git archive 8ef26cc -- scripts/book_manifest.json chapters chapters_en codes/chapters/ch00/research codes/chapters/ch00/research_en | tar -xf - -C "$previous"
.venv/bin/python scripts/bilingual_triage.py --root "$previous" --legacy-markers --tsv previous.tsv
~~~

## English

The [reading table](../reports/bilingual_conditions.tsv) records 1,912 condition and direction flags in revision `061d576`. The index starts at 1 after the TSV header. Of these, 1,234 matched at the proposed locations, 600 matched after realignment and 78 differed. The table preserves the earlier findings. The `edited_lines` column points to changes in `5ea7cf3` for 74 differences and one shared mathematical error.

Rows 1909 and 2991 retain differences in license detail. Check the same handbook terms. The extra studies in row 2397 do not enter the six-sample calculation. For row 2721 restrict the comparison to Nova 2.5. In Chapter 5, line 554, read 3.6 as the pre-Softmax logit at index 4. Softmax converts the logits to probabilities. Line numbers and queue positions can change when the manuscript changes.

Run `.venv/bin/python scripts/bilingual_triage.py --json --tsv review.tsv > review.json` from the repository root. For each numbered section in the review output, compare the two source locations, first-use evidence, units and conditions. Group zero is the preamble. The [reading notes](../reports/bilingual_readings.json) cover 34 documents (205 section pairs, 439 numbered + 24 unnumbered display pairs for 463 display pairs total alongside 443 real `\tag` display equations in the manuscript, and 272 table pairs), pairing both headings with a claim and a limiting condition in Chinese. Currently 1 display pair differs after whitespace normalization (`chapters/10_voice-agent-engineering.md:139`, an equivalent display formula wrapped across lines in the English blockquote), registered in `display_differences` with a reconciliation note keyed by the SHA-256 fingerprints of both TeX strings to detect stale observations.

Read the original locations before any suggested match. A unique numeric sequence can still identify unrelated claims. Prioritize sign, inequality, unit and implication differences. Inspect the separate additional queue for exchanges of values or operators that preserve the unordered totals. A successful structural check establishes neither translation equivalence nor source verification.
