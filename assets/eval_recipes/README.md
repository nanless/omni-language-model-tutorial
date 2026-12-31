# 多角度评测配方、极端难例槽位与官方试听卡片（`assets/eval_recipes/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录集中存放全书 `Vol.5` 评测体系与官方试听生态的三份机器可读权威注册表，配合零硬编码模型分的统一命令行评测器 [`codes/recipes/eval_bench.py`](../../codes/recipes/eval_bench.py) 使用。

## 目录文件总览

| 文件 | 记录规模 | 核验/快照日期 | 核心职责与防虚构硬约束 |
| :--- | :--- | :--- | :--- |
| [`benchmarks_cli.json`](benchmarks_cli.json) | **60 题（`Q-01`～`Q-60`）/ 16 视角（`A01`～`A16`）** | `2026-12-25` | 机器可读多角度 CLI 评测配方注册表；`no_hardcoded_scores: true`，严格不包含任何硬编码模型跑分 |
| [`ch34_hardcases_diff.jsonl`](ch34_hardcases_diff.jsonl) | **5 条极端难例（`HC-01`～`HC-05`）** | `2026-12-25` | `Ch 34` 多模型难例差异对照注册表；采用 **Plan B2 诚实槽位**（`evidence_grade: "analytical_reference_slot"`，`measured_outputs: []`），不填造未实测模型输出 |
| [`demo_cards_v3.json`](demo_cards_v3.json) | **32 张官方 Demo 卡片（`OD-01`～`OD-38` 活跃集）** | `2026-12-28` | 实时核验官方交互/试听链接库（`online: 29`、`sleeping_space: 1`、`meta_edge_400_fallback: 2`）；`no_audio_redistribution: true`，仅外链不二次分发第三方音频 |

## 一、`benchmarks_cli.json`：16 个诊断视角与 60 题评测配方

全部 60 题（`Q-01`～`Q-60`）与 `Vol.5` 三篇基准剖析章逐一锚定：

| 视角 ID | 覆盖题号 | 对应正文 | 诊断视角主题 |
| :--- | :--- | :--- | :--- |
| `A01` | `Q-01`～`Q-04` | `Vol.5 Ch32` | 抗噪、混响与多失真转写稳健性 |
| `A02` | `Q-05`～`Q-08` | `Vol.5 Ch32` | 方言、口音与语码转换识别 |
| `A03` | `Q-09`～`Q-12` | `Vol.5 Ch32` | 热词专名、长句规范化与流式同传 |
| `A04` | `Q-13`～`Q-16` | `Vol.5 Ch32` | 多说话人重叠分离与说话人日志 |
| `A05` | `Q-17`～`Q-20` | `Vol.5 Ch32` | 神经 Codec 重建、声调擦音与零样本合成 |
| `A06` | `Q-21`～`Q-24` | `Vol.5 Ch33` | 反文本捷径与反听觉失明诊断 |
| `A07` | `Q-25`～`Q-28` | `Vol.5 Ch33` | 多步声学推理与复杂跨学科理解 |
| `A08` | `Q-29`～`Q-32` | `Vol.5 Ch33` | 副语言反讽、情绪与韵律语义翻转 |
| `A09` | `Q-33`～`Q-36` | `Vol.5 Ch33` | 超长录音检索、多轮记忆与指令格式遵循 |
| `A10` | `Q-37`～`Q-40` | `Vol.5 Ch33` | 音乐视听互补、自动裁判偏差与垂类声学 |
| `A11` | `Q-41`～`Q-44` | `Vol.5 Ch33` | 全双工停顿保持、附和与自然接话 |
| `A12` | `Q-45`～`Q-47` | `Vol.5 Ch34` | 全双工打断、已播自听回环与推测执行 |
| `A13` | `Q-48`～`Q-51` | `Vol.5 Ch34` | 语音智能体工具事务与真人体验对齐 |
| `A14` | `Q-52`～`Q-54` | `Vol.5 Ch34` | 音频越狱攻击、跨模态对抗与防过度误拒 |
| `A15` | `Q-55`～`Q-57` | `Vol.5 Ch34` | 语音深伪鉴伪、局部篡改定位与跨编码泛化 |
| `A16` | `Q-58`～`Q-60` | `Vol.5 Ch34` | 神经水印抗攻击、声纹隐私与综合口语遗忘审计 |

## 二、`ch34_hardcases_diff.jsonl`：Plan B2 诚实槽位契约

5 条难例（`HC-01` 语码切换、`HC-02` `RT60 = 1.25 s` 远场强混响、`HC-03` 副语言低降调反讽、`HC-04` 全双工 `180 ms` 重叠抢话、`HC-05` 声调擦音与句中自纠正）均绑定随仓真实音频路径与精确 `audio_sha256`：

- 当前所有条目保持 `evidence_grade: "analytical_reference_slot"` 与 `measured_outputs: []`，仅记录可验证的声学真值属性与失效机理假设，不伪造任何多模型实跑分数；
- 每条内置 `a800_replay_contract`（锁定 `1× NVIDIA A800-SXM4-80GB / sm_80 / CUDA 12.4`、`temperature=0.0`、`seed=42` 及待回填字段），仅在真实验证硬件完成确定性复跑并登记模型/提交 SHA 后方允许升级为 `measured_local_gpu`。

## 三、命令行联动与离线干跑验证

[`codes/recipes/eval_bench.py`](../../codes/recipes/eval_bench.py) 原生加载上述注册表，并在干跑与实测模式中强制检查硬件架构策略（`sm_80` 禁原生 FP8 与 `cu130`）、四条音频评测红线、八要素契约、`AR-01` 反听觉失明遮音门禁以及 `ch34_hardcases_diff.jsonl` 的音频文件与 SHA-256 完整性：

```bash
# 列出全部 16 个诊断视角（A01..A16）或 60 题评测配方（Q-01..Q-60）
.venv/bin/python codes/recipes/eval_bench.py --list-angles
.venv/bin/python codes/recipes/eval_bench.py --list-recipes

# 纯 CPU 离线干跑：核验注册表零硬编码分、AR-01 遮音门禁与 5 条极端难例 SHA-256
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --arch sm_80 --dtype bf16
```

## 关联入口

- 统一 CLI 评测入口：[`codes/recipes/eval_bench.py`](../../codes/recipes/eval_bench.py)
- 对应正文章节：[第 31 章 · 音频评测原则与四大红线](../../chapters/31_eval-principles-anti-shortcuts.md)、[第 32 章 · 赛道 1–2 基准与 20 题](../../chapters/32_benchmarks-tracks-1-2-cases.md)、[第 33 章 · 赛道 3–5 基准与 24 题](../../chapters/33_benchmarks-tracks-3-5-cases.md)、[第 34 章 · 赛道 6–7 基准、16 题与 5 条极端难例](../../chapters/34_benchmarks-tracks-6-7-hardcases.md)
- 生态与许可台账：[`ecosystem/README.md`](../../ecosystem/README.md)、[HB-06](../../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)
