# 双语段落、公式与表格怎样复核（v3.0.0）

[English](#english)

先为每一节选一个可反驳的断言。例如全模态主干的衰减更新若只改写当前键方向，是否就能保证正交方向的旧值不变？将另一键的旧值设为 5，衰减门设为 0.9。两个定向项在这个键上的投影都为零，全局衰减仍会让读数变成 4.5。

当前 v3.0.0 实时双语分诊覆盖 **52 篇核心双语文档**（**44 篇主文与附录 + 8 篇研究手册 `HB-00`–`HB-07`**），实时结构统计为 **344 对二级节**、**622 对显示式（含 601 处 `\tag` 编号显示式）**、**459 对表格**与 **`0` 对去空白异形 TeX 显示式**。两语各自的行号、首见行内公式、量纲、条件和脚注位置从当前 Markdown 实时读取。围栏代码、标题和表格不参与段落配对，表格另按表头与数据行核对。

> **历史基线快照说明**：仓库 `reports/` 中保留的 [`bilingual_readings.json`](../reports/bilingual_readings.json)（早期 34 篇文档 / 205 节双语核读基线）与 [`bilingual_conditions.tsv`](../reports/bilingual_conditions.tsv)（提交 `061d576`/`f81f88c4` 重组前章节路径与行号的 1,912 条条件/方向线索核读）均为**历史基线快照**，用于追溯早期审校记录；现行 52 篇文档的实时双语对齐状态以运行 `scripts/bilingual_triage.py` 与 `scripts/review_bilingual.py` 的当前输出为准。

## 条件和方向怎样判读（历史快照复查口径）

[逐项核读表](../reports/bilingual_conditions.tsv)（历史基线快照）使用 `061d576` 的对照队列。可在该提交运行下方的 TSV 导出命令复查，`queue_index` 从表头之后的第 1 条开始计数。自动配对的原始行号保存在 `zh` 和 `en`，核读时实际找到的对应位置见 `read_at`。一侧为空时需查看邻段，不能仅凭空值认定漏译。

该历史基线共读 1,912 条条件与方向提示：1,234 条在原位置相符，600 条重定位后相符，78 条存在差异。表中保留了核读时的判断与原因。`edited_lines` 列出提交 `5ea7cf3` 中相关的修改位置，74 条差异已据此修订；另有 2188 号双语说法相同，但两版均须按 $500\ln(1.2)$ 复算裁剪端点。其余 4 条保留两版详略差异（1909 与 2991 号涉及许可条款，2397 号补充研究不入六样本计算，2721 号预算比较仅取共列的 Nova 2.5）。

复核记录针对条件与方向两类线索，不能外推到每条数值和未配对段落。正文重组与编辑会改变自动队列，现行版本请直接重跑实时分诊脚本并按段落内容核对。

## 重放与读表

在仓库根目录执行。无参数运行只打印当前 52 篇文档的实时统计，加入 `--json` 输出完整记录，`--tsv` 可把逐项线索和建议位置导出到指定文件。

~~~sh
.venv/bin/python scripts/bilingual_triage.py
.venv/bin/python scripts/bilingual_triage.py --json --tsv review.tsv > review.json
.venv/bin/python -m unittest tests.test_bilingual_triage tests.test_bilingual_examples
~~~

每份文件的第 0 组是第一节前的导言，全书 52 篇文档当前共含 **344 个有标题的二级节**。`sections` 包含每节两语的首见信息。`displays` 覆盖 **622 对显示式**（含 **601 处 `\tag` 编号显示式**），当前去空白后仍不相同的异形 TeX 显示式数量为 **`0`**（早期 1.0/2.0 曾登记过的单条折排差异已在 v3.0 彻底消除）。`tables` 提供 **459 对表格**的位置和行数，表头计一行，分隔线不计。每条线索都能回到对应的源文件和节。

1. 先读 `original` 队列的 `zh`、`en` 和原始标志。差异可能来自漏译，也可能只是前面多拆了一段。若数字顺序或题号在本节两侧都只出现一次，脚本会按先后顺序尝试重配，并保留原始和建议的两组行号。多条原始提示可以指向同一对重配位置。一个重配建议仍须核对主语及上下文。
2. 优先查 `direction` 的正负、量纲、比较方向和必要条件，再查 `condition` 的假设与例外、`numbers` 的数值差异、`unpaired` 的单边段落或单边表行。`format` 和 `realigned` 表示规范写法或调整对位后当前规则不再报警，仍要检查两边的结论是否等强。`additional` 队列另列原流程未报出的顺序变化。例如调换两个变量的负号或把两列阈值交换，值的集合可保持不变。
3. 任意显示式变更时，必须保证中英 TeX 表达式规范一致（`different_tex == 0`），并按两语上下文复算适用前提。等式文本相同仍需检查边界条件与量纲说明。

无参数执行通过表示 52 篇文档的节标题、显示式与表格结构能与当前版本对齐。若要把任何原始词面警报都视为失败，使用 `scripts/review_bilingual.py --strict`。本工具不会把自动重配视作人工逐句校译，也不会代替一手文献核实。

## 高风险线索复看（历史 `8ef26cc` 基线教学案例）

下表保留早期 `8ef26cc` 基线复核中的典型高风险线索作为人工审校范例（基线原始队列含 11 条显式数值符号差异与 14 条充要条件差异）。表内章节号对应历史提交 `8ef26cc` 位置，仅作审核思路示范；现行 v3.0.0 章节结构见 [`docs/learning-path.md`](learning-path.md)。

| `8ef26cc` 基线位置 | 条数 | 对照计算或例外 |
|---|---:|---|
| 流式还原与状态衰减更新 | 2 | 中文上标负指数与英文 TeX 指数均为 −16。单位键回读的旧值系数为 α(1−β)，两门等于 1 只是完全覆写特例。 |
| 延迟排程偏移与均衡损失 | 2 | 同一帧内更粗层的偏移须严格更小。均衡损失等式要求 f 与 P−f 正交，取 f=(0.5,0.5)、P=(0.72,0.28) 内积为零但两向量不同。 |
| 导数边界与分段条件 | 6 | 按 s 的符号分开找端点。两端导数非负要求 −1≤s≤2/(π−2)。当 s=−1 时八等分内部七点中有四点满足早期条件。 |
| 停顿比例与跨域情感差值 | 2 | 比峰值低 18 dB 与相对峰值 −18 dB 同向，恰在边界的帧不计为停顿。跨域 WA/UA 变化须保持差值符号一致。 |
| 谱平坦度保护项 | 1 | 两频点功率都为 4 时，两均值都为 4+ε，等于 1 的量是平坦度。有限正保护项使单峰比值仍为正。 |
| 分层量化与声码器对照表 | 2 | 同收敛条件下 PESQ 变化为 3.16−3.21=−0.05，体积减幅约 58%。SI-SDR 由 41.54 变为 37.33 dB，损失 4.21 dB。 |
| 帧移归一化 RTF 算例 | 2 | C−1 在 C=6 时为 5，代入得 91 ms，除以新增 80 ms 得 1.1375，误除以整窗 320 ms 只得 0.284375。 |
| 先验中心与 KL 归零条件 | 1 | 先验中心是目标帧。全零目标和单位方差使原点也满足 KL 归零条件。 |
| 二元奖励组方差归零 | 2 | 样本方差在组内全对或全错时为零，写成 p 的 G 次方加 (1−p) 的 G 次方还需要独立同分布前提。 |
| 双峰缩放因子与零峰值边界 | 2 | 两峰均正且两侧等权时，取 64 与 1 得缩放因子 8；若仅一侧峰值为零，不能用有限正数拉平。 |

复查历史提交时可用当前脚本读取旧版 Markdown，并启用 `--legacy-markers` 重放旧版解析行为；日常 v3.0 复核无需兼容参数。

~~~sh
previous=$(mktemp -d)
git archive 8ef26cc -- scripts/book_manifest.json chapters chapters_en codes/chapters/ch00/research codes/chapters/ch00/research_en | tar -xf - -C "$previous"
.venv/bin/python scripts/bilingual_triage.py --root "$previous" --legacy-markers --tsv previous.tsv
~~~

## English

Run `.venv/bin/python scripts/bilingual_triage.py --json --tsv review.tsv > review.json` from the repository root. Under `v3.0.0`, live structural triage covers **52 core bilingual documents** (**44 chapters & appendices + 8 source handbooks `HB-00`–`HB-07`**): **344 section pairs**, **622 display equation pairs** (**601** with `\tag`), **459 table pairs**, and **`0` divergent TeX display pairs** after whitespace normalization. Group zero is the preamble before the first numbered heading.

> **Historical baseline snapshots**: Both [`reports/bilingual_readings.json`](../reports/bilingual_readings.json) (early 34-document / 205-section baseline) and [`reports/bilingual_conditions.tsv`](../reports/bilingual_conditions.tsv) (1,912 condition and direction flags archived at commit `061d576`/`f81f88c4`, where 1,234 matched in place, 600 matched after realignment, and 78 differed with 74 edits in `5ea7cf3`) are preserved strictly as **historical baseline snapshots**. Always treat live `scripts/bilingual_triage.py` output as authoritative for the current 52-document corpus.

Read the original locations before any suggested realignment. A unique numeric sequence can still match unrelated claims. Prioritize sign, inequality, unit, and implication differences, and inspect the separate `additional` queue for swapped values or operators that preserve unordered totals. A passing structural check establishes neither translation equivalence nor primary-source verification.
