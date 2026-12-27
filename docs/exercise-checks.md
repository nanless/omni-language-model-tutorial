# 怎样核对习题的输入和结果

[English](#english)

先按题号确定要算的例子。在仓库根目录运行下面的命令。第一条列出中英题干、练习方式和配套命令。第二条执行同号示例并比较指定字段。第三条改变条件，第四条核对全书所有登记项。

~~~sh
.venv/bin/python scripts/review_exercises.py --id E06-01 --json
.venv/bin/python scripts/review_exercises.py --id E06-01 --verify
.venv/bin/python scripts/review_exercises.py --id E18-09 --transfer
.venv/bin/python scripts/review_exercises.py --verify --json
~~~

> **章节编号与底层目录提示**：下方所有题号均采用**现行 26 章正文编号**（如第 11 章对应底层兼容目录 `ch09`、第 14 章对应 `ch13`、第 15 章对应 `ch14`、第 18 章对应 `ch15`、第 20 章对应 `ch19`；完整映射见 [HB-00](../codes/chapters/ch00/research/README.md) 与 [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md)）。直接按正文编号运行练习可使用统一语义入口（如 `.venv/bin/python scripts/omni_lab.py run E18-09` 或 `.venv/bin/python scripts/omni_lab.py run ch18 --exercise E18-09`；执行 `pip install -e . --no-deps` 后也可直接运行 `omni-lab run E18-09`）。

例如，E06-01 的 100 帧、8 层、12.5 Hz 与扩展例的 300 帧、16 层、25 Hz 都要等 640 ms 才能拼齐首帧。若只核对这一个数，就无法辨认两个输入。先在 `worked_example` 下找出题面的展平步数 800 和延迟排程步数 107，再对照扩展字段中的 4,800 步和 315 步。换成 101 帧时，题面分支的延迟排程应增加一步。

## 怎样看核验范围

- 338 个正文 CLI 题号加上 4 个纯命令行扩展，共 342 条自动化校验映射（全书 23+23 册独立习题册另配 **12 道独立 `CAP-XX` 系统设计大题** `CAP-03/04/05/06/07/09/10/11/13/14/15/19`，开放架构设计按独立评分量规审阅，与 338 道 CLI 题分开计数）。`E11-09`～`E11-12`（位于第 11 章底层兼容包 `ch09`）没有对应的正文题干。附录 B（第 22 篇）的一张合并卡可以服务两题，检查时按正文题号拆开对应字段。例如 `--id E22-03` 检查第二张卡的声调误差，`--id E22-04` 检查同一张卡的接缝。
- [核对表](../scripts/exercise_numeric_checks.py)手写期望值。每条记录给出核验依据、字段路径、期望值、实际值和绝对容差。`calculation` 用算式、计数或手算值，`fixture` 用固定种子、小例、表格或独立复算的参考值，`condition` 只验证边界条件或不变量。浮点容差按输出精度设置，布尔值与数字分开比较。
- 默认核对 751 个指定字段。某题通过表明该组字段符合预期。它不能证明所有输出都正确，也不能代替完整证明、真人评测、外部榜单复测或许可审定。
- `--transfer` 单独执行 57 个对照，覆盖 24 个题号（含全表 25 个标为`参数迁移`条目中的 15 个，另含 9 个扩展对照条目，如前哨、`E03-11`、`E14-01`、`E18-09` 等）。`E11-11` 的固定示例没有可换参的入口，迁移题单独从重复文本计数，默认回调的结果仍须用 `--verify` 核对。参见[换参条件](../scripts/exercise_transfer_checks.py)。
- 附录 C（第 23 篇）的六个程序分别检查章节中的推导与极限。`E23-05` 题设利用率为 0.75，程序另以 0.8 为例。`E14-01` 的 H100 和 `E18-09` 的 45° 手算例，请用 `--transfer` 检查。默认程序分别使用其他硬件档和角度。

核对列表时逐个比较元素。例如，`E04-05` 检查六个模型的名称、词错率和吞吐量。`E15-12` 的两个场景各有三个候选，交换名单仍会报错。指定 `--transfer --id E20-06` 只执行该题。将输入从线性轨迹换成中间帧为 1 的三点脉冲，平滑系数从 0 变为 4 时，末值应从 0 变为 8/25。线性轨迹的二阶差分始终为零，无法发现平滑参数被忽略。

新增或改动练习时，先从题干、独立推导或固定的手算小例写出对照，再运行题目。不要用同一个函数的输出反写期望值。[变异测试](../tests/test_exercise_numeric_checks.py)检查字段对调、错误单位、非有限值、输入错配和合并卡串题。[换参测试](../tests/test_revision_review.py)还会检查输入种子、相同结果来自不同配方以及常量输出。

## English

Run the commands above from the repository root. The first shows bilingual prompts, suggested practice modes and CLI commands. The second checks named output fields. The third changes an input. The fourth runs the entire ledger.

In E06-01 the paper example (100 frames, 8 codebooks, 12.5 Hz) and extension (300 frames, 16 codebooks, 25 Hz) both take 640 ms to assemble the first frame. Check 800 flattened and 107 delayed steps in `worked_example` separately from the extension's 4,800 and 315 steps. One extra input frame must add one delayed step.

The 342 automated catalog rows cover 338 current textbook CLI IDs (26-chapter numbering) and four CLI-only cases in Ch 11 (`ch09`), `E11-09` through `E11-12` (the 23+23 standalone workbooks also include **12 standalone `CAP-XX` system-design capstones** `CAP-03/04/05/06/07/09/10/11/13/14/15/19`, evaluated by design rubrics and counted separately from the 338 CLI exercises). The two exercises sharing an Appendix B card use different output fields. Use current textbook IDs with `--id`. For example, `E22-03` checks pitch and `E22-04` checks a seam in the second CLI card.

The 751 checks report a field path, reference, observation and absolute tolerance. A `calculation` uses arithmetic or a count. A `fixture` checks a specific example or a recorded reference. A `condition` checks a boundary or invariant. A passing result covers only those fields. It cannot certify the proof, other parameters or real-world performance.

The 57 separate `--transfer` controls cover 24 exercise IDs (15 of the 25 catalog entries tagged `参数迁移` plus 9 extended control entries such as Quickstart `00a`, `E03-11`, `E14-01`, and `E18-09`). `E11-11` varies the repeated text in an independent paper count since its CLI example has fixed inputs. The H100 example in `E14-01` and 45-degree example in `E18-09` use `--transfer`. The section-level verifier for `E23-05` uses 0.8 utilization, while the paper question uses 0.75.

List checks compare entries, including the six models and their measurements in `E04-05` and the two distinct candidate lists in `E15-12`. Use `--transfer --id E20-06` to run just that exercise. A three-frame impulse [0, 1, 0] changes its last value from 0 to 8/25 as the smoothing penalty rises from 0 to 4. A linear ramp has zero second differences and would hide an ignored penalty.

Write references from independent reasoning before running the exercise. For regression tests run the following command.

~~~sh
.venv/bin/python -m unittest tests.test_exercise_numeric_checks tests.test_revision_review.IndependentCases
~~~
