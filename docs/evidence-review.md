# 怎样核对上游版本和引用依据

[English](#english)

在仓库根目录执行以下命令。它们只读本地文件，无需下载模型或安装上游项目。

```bash
.venv/bin/python scripts/review_evidence.py --check
.venv/bin/python scripts/review_evidence.py --upstream C1-20
.venv/bin/python scripts/review_evidence.py --list-upstreams
.venv/bin/python scripts/review_evidence.py --reference 2510.07978
.venv/bin/python scripts/review_evidence.py --reference 2510.07978v1
.venv/bin/python scripts/review_evidence.py --claim E14-08
.venv/bin/python scripts/review_evidence.py --list-claims
```

## 从固定版本到复现实验

[锁表](../codes/chapters/ch00/SOURCES.lock.json)给出九类项目的固定提交、锁定日期、入口、代码和权重许可说明。`--list-upstreams` 按锁表逐仓补入[阅读与实验记录](../reports/upstream_readings.json)。例如 C1-20 的张量轴序可追到该提交的两个函数。`recorded_on` 是整理日期。没有单独取得 Git 文件标识时，`blob_sha` 保持为空，仍可按提交、路径和行号复查。

| 字段 | 可以据此判断的范围 |
| --- | --- |
| `source_review` | `pin_only` 仅有固定版本。`selected_passages` 只读了所列片段，可能只涉及许可文件。 |
| `reproduction` | 缺少实验记录时为 `not_run`。`installed`、`ran` 与 `metrics_compared` 分别表示安装、运行和对照指标。 |
| `data`、`dependencies` | 分别记复现数据和依赖，未评估时保留 `unassessed`。锁表的混合备注不自动填入这两栏。 |

有复现实验时，在 `experiments` 下以锁表 ID 登记 `commit_sha`、`stage`、`date`、`environment`、`command`、`weights`、`data`、`dependencies`、`evidence` 与 `limitations`。对照指标另附 `protocol`、`reference`、`observed`、`tolerance` 和 `agreement`。比较结果允许 `yes`、`no` 或 `inconclusive`。换提交后应重新阅读或复跑才可沿用结论。

离线检查具体选择范围时使用[上游脚本](../codes/chapters/ch00/upstream/fetch_upstreams.py)。第一条检查锁表与已有检出，第二条打印默认计划，第三条在未明确接受相应许可条件时应拒绝并返回非零。查阅 C9-08 的公开许可文件不会授予下载权限。

```bash
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --project C9-08
```

## 从编号到可核对的结论

以 E14-08 为例，[VoiceAgentBench 第 3.2.2 节和表 3](https://arxiv.org/html/2510.07978v1)分列了三类任务。Qwen2.5-Omni 7B 的填参分数依次为 1.25%、0% 和 0.29%，取算术均值得到约 0.51%。单工具选择率 99.75% 只覆盖第一类。要估计选对工具之后的填参成功率，还需要同批查询的联合结果。

[题名索引](../reports/reference_titles.json)来自先前逐项读取的 arXiv 条目。程序按[全书清单](../scripts/book_manifest.json)重新定位双方主文与手册中的编号，从二级标题识别正文、延伸阅读和 HB-06 勘误区，同一行的相同拼写只记一次。禁用编号留在勘误区，不进入可用题录。查基础编号返回全部版本，带后缀时仅返回相应版本的命题和出现位置。其他拼写另列在 `other_spellings`，其中可能包含未注明版本的链接。

[命题记录](../reports/claim_readings.json)按具体断言登记，允许引用无编号的标准、模型卡和数据页。`source_read` 表示本次回看原始出处的指定部分，`prior_reading` 沿用前轮阅读笔记，`pending` 缺少支持该命题的充分材料。未列的断言一律待核。新增命题应保留定位、条件、检索用的中英同一行关键词和原文版本。带版本的编号必须与出处链接一致。

`--check` 检查本地表格、锁定提交、题名集合、版本和双语定位。它不访问远端，不复算论文实验，也不判断命题是否从原文推出。价格、许可和临床用途需要在采用前重新核对相应版本、时间与适用范围。

## English

Run the commands at the top from the repository root. Queries and checks are offline. The upstream list joins every lock entry with [reading notes and experiment records](../reports/upstream_readings.json). A passage may cover only the license header. A missing experiment means `not_run`, with data and dependencies assessed separately. An installation or a successful run cannot establish metric agreement. Use the fetcher's `--verify` to inspect local pins and `--dry-run` to preview selection. The C9-08 example above must fail without the required opt-in.

The [title index](../reports/reference_titles.json) supports discovery. Search a base arXiv ID for all versions or a suffixed ID for that specific revision. Other spellings are listed separately. The [claim ledger](../reports/claim_readings.json) distinguishes a passage read during this review (`source_read`), an earlier reading (`prior_reading`), and insufficient evidence (`pending`). Unlisted assertions remain unassessed. Follow `--claim E14-08` to [Table 3](https://arxiv.org/html/2510.07978v1) to compare the three parameter-filling scores with the single-task selection score. Their denominators differ.

The checker validates local records and bilingual text locations. It cannot confirm external content, clinical suitability, license compliance, pricing or experiment results.
