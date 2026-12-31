# 怎样核对习题的输入和结果（v3.0 双命名空间）

[English](#english)

先按 v3.0 现行正文题号确定要算的例子。在仓库根目录运行下面的命令：第一条列出中英题干、练习方式、注册表来源（`legacy` 或 `v3`）与配套命令；第二条与第三条分别执行既有多流核（`E12-01`）与 v3 新增推理核（`E22-11`）的字段核验；第四条执行换参迁移探针；第五条核对全书全部 502 条登记映射。

~~~sh
.venv/bin/python scripts/review_exercises.py --id E12-01 --json
.venv/bin/python scripts/review_exercises.py --id E12-01 --verify
.venv/bin/python scripts/review_exercises.py --id E22-11 --verify
.venv/bin/python scripts/review_exercises.py --id E22-11 --transfer
.venv/bin/python scripts/review_exercises.py --verify --json
~~~

> **v3.0 双命名空间与单一注册源**：全书习题采用 **v3.0 双命名空间**，统一由 [`schema/exercise_registry_v3.json`](../schema/exercise_registry_v3.json) 注册映射：
> - **正文与题解编号（`book_id`）**：面向读者的 38 + 38 册独立题解使用现行 v3.0 章节编号（`ex01`–`ex38`，共 **420 道活跃 CLI 题**），如第 12 章多流延迟排程题为 `E12-01`、第 22 章流式服务题为 `E22-01`～`E22-12`。
> - **底层 CLI 运行主键（`cli_spec_id`）**：零修改兼容 23 个既有物理包（`codes/chapters/ch00..ch22`，`legacy` 注册表）并叠加 **6 个 v3 快速习题包**（`codes/kernels/exercises/vol1..6_v3_exercises.py`，`V3-EXX-YY`，`v3` 注册表）。例如 `E12-01` 映射到底层 `E06-01`，`E22-01` 映射到底层 `E14-01`，`E22-11` 映射到新增核 `V3-E22-11`。统一执行入口支持直接传正文题号（如 `.venv/bin/python scripts/omni_lab.py run E22-11` 或安装后运行 `omni-lab run E22-11`）。

以 `E12-01`（底层 `E06-01`）为例：100 帧、8 层、12.5 Hz 与扩展例的 300 帧、16 层、25 Hz 都要等 640 ms 才能拼齐首帧。若只核对这一个数，就无法辨认两个输入。先在 `worked_example` 下找出题面的展平步数 800 和延迟排程步数 107，再对照扩展字段中的 4,800 步和 315 步。换成 101 帧时，题面分支的延迟排程应增加一步。以 `E22-11`（`V3-E22-11`，FlashAttention 安全在线 Softmax）为例，`--verify` 校验纯整数基准 `30.0` 与全 $-\infty$ 掩码零 NaN，`--transfer` 进一步扰动分块尺寸与极端值，确认不是常量硬编码。

## 怎样看核验范围

- **502 条登记映射与 16 道独立系统设计大题**：`schema/exercise_registry_v3.json` 共登记 **502 条 CLI 映射**（**420 道活跃正文 CLI 题**〔256 道沿用既有包 + 164 道 v3 新增题〕+ **82 项归档兼容 CLI 扩展**），全量 `--verify` 覆盖全部 502 行、**1,677 项指定字段校验**（既有 751 项 + v3 6 题包 **926 项数值校验**）。此外，[`exercises/capstones.md`](../exercises/capstones.md)（英文 [`exercises_en/capstones.md`](../exercises_en/capstones.md)）另配 **16 道独立系统设计大题（`CAP-01`–`CAP-16`）**，按架构评分量规独立审阅，与 420 道 CLI 题分开计数。
- **独立非循环真值预言机**：既有核对表 [`scripts/exercise_numeric_checks.py`](../scripts/exercise_numeric_checks.py) 与 v3 核对表 [`scripts/exercise_numeric_checks_v3.py`](../scripts/exercise_numeric_checks_v3.py) 均手写独立期望值，不得由被测代码自身输出反写测试期望。每条记录给出核验依据（`calculation` / `fixture` / `condition`）、字段路径、期望值、实际值和绝对容差，布尔值与数字分开比较。某题通过表明该组字段符合预期，不能替代完整数学证明、真人评测或外部榜单复测。
- **212 项参数迁移探针（`--transfer`）**：既有换参表 [`scripts/exercise_transfer_checks.py`](../scripts/exercise_transfer_checks.py)（57 项）叠加 v3 迁移表 [`scripts/exercise_transfer_checks_v3.py`](../scripts/exercise_transfer_checks_v3.py)（**40 套 v3 纯 NumPy 核 / 155 项迁移探针**），合计 **212 项独立换参对照**。支持按题号单独执行，例如 `.venv/bin/python scripts/review_exercises.py --id E22-11 --transfer` 或 `--id E20-06 --transfer`。
- **学生填空校验（48 项任务）**：`codes/chapters/ch*/student/` 映射了 **48 项学生填空任务**，执行 `.venv/bin/python scripts/omni_lab.py check` 可独立核验作答，防止题解泄露。

新增或改动练习时，先从题干、独立推导或固定的手算小例写出对照，再运行题目。变异与回归测试检查字段对调、错误单位、非有限值、输入错配、合并卡串题以及常量输出。

## English

Run the commands above from the repository root. The first lists bilingual prompts, practice modes, registry source (`legacy` or `v3`), and CLI commands; the second and third verify a legacy-backed exercise (`E12-01`) and a v3-native exercise (`E22-11`); the fourth runs a dedicated transfer perturbation probe; and the fifth verifies all 502 registered rows.

> **v3.0 Dual Namespace & Single Registry**: [`schema/exercise_registry_v3.json`](../schema/exercise_registry_v3.json) maps reader-facing workbook IDs (`book_id`, 420 active CLI exercises across `ex01`–`ex38`) to underlying CLI runners (`cli_spec_id`) spanning both the 23 backward-compatible legacy physical packages (`codes/chapters/ch00..ch22`) and the 6 fast v3 exercise packages (`codes/kernels/exercises/vol1..6_v3_exercises.py`, `V3-EXX-YY`). For example, `E12-01` maps to legacy `E06-01`, `E22-01` maps to legacy `E14-01`, and `E22-11` maps to `V3-E22-11`. Run any active ID directly via `.venv/bin/python scripts/omni_lab.py run <ID>`.

In `E12-01` (legacy `E06-01`), the paper example (100 frames, 8 codebooks, 12.5 Hz) and extension (300 frames, 16 codebooks, 25 Hz) both take 640 ms to assemble the first frame; check 800 flattened and 107 delayed steps separately from the extension's 4,800 and 315 steps. In `E22-11` (`V3-E22-11`, FlashAttention Safe Online Softmax), `--verify` checks the integer-exact `30.0` anchor and all-`$-\infty$` zero-NaN edge case while `--transfer` perturbs block geometry and extremes.

The registry tracks **502 CLI mappings**: **420 active textbook CLI exercises** (256 legacy-backed and 164 v3-native) plus **82 archived compatible CLI extensions**. These mappings are backed by **1,677 named field checks** (751 legacy and **926 v3 numeric checks** across 6 v3 packages), **212 `--transfer` probes** (57 legacy and **155 transfer probes across 40 v3 pure-NumPy kernels**), and **48 mapped student fill-in tasks**.

Separately, [`exercises_en/capstones.md`](../exercises_en/capstones.md) provides **16 standalone system-design capstones (`CAP-01`–`CAP-16`)** graded by design rubrics and counted separately from the 420 CLI exercises.

Write every reference expectation from independent derivation or fixed hand calculations before running the exercise—never copy solver outputs into oracles. Run regression and mutation checks with:

~~~sh
.venv/bin/python -m unittest tests.test_exercise_numeric_checks tests.test_revision_review.IndependentCases
~~~
