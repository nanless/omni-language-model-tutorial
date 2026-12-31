# 实战营 5：Thinker 打包隔离、六大 RLVR 优化器、MGRD/DuplexPO 与 SARSteer 安全红队

🌐 **简体中文** ｜ [English](README_EN.md)

本实战营聚焦全模态 Thinker 后训练（SFT/RLVR）与安全上线前的最后一道数学门禁。全部模块仅依赖 Python 标准库与 NumPy，在纯 CPU 离线环境下 2 秒内完成端到端数值验证，并与 [`codes/omni_mini/`](../../codes/omni_mini/) 六站式有状态流水线无缝衔接。

## 本营目标

- 验证变长样本打包（`cu_seqlens` 块对角因果掩码）与逐样本独立前向的数值等价性（误差 $< 10^{-12}$），量化忘记隔离时的跨样本注意力泄露对数，并核对 `labels = -100` 对音频前缀的“梯度严格为零但注意力严格为正”隔离契约。
- 实现并核验六大 RLVR 优化器（GRPO / Dr.GRPO / DAPO / GSPO / CISPO / SAPO）与 Schulman 无偏正定 $k_3$ KL 估计子的解析梯度和中心有限差分一致性。
- 验证 MGRD 反事实探针剥离文本捷径盲答样本的奖励分解，以及 DuplexPO 全双工关键时间窗的精准帧级梯度门控。
- 实现基于经济 SVD 零空间投影的 SARSteer 正交安全转向向量，验证高维正交误差 $< 10^{-12}$ 与良性误拒率 `0%`。
- 执行 `AR-01` 至 `AR-08` 全套音频反盲与红队 fail-closed 审计，并对接随仓真实反讽语音 `sarcasm_zh_ironic.wav` / `sarcasm_zh_sincere.wav` 及 `codes/omni_mini/` S04～S06 状态账本。

## 模块数据流

```text
  变长打包样本 + 真实反讽 WAV (sarcasm_zh_ironic / sincere) + codes/omni_mini/ S04-S06 状态账本
         │
         ├──▶ [packing_and_masking.py]  ──▶ cu_seqlens 块对角因果等价性 & labels=-100 梯度/注意力分离
         ├──▶ [rlvr_and_duplexpo.py]    ──▶ 六大 RLVR 优化器 / KL k3 有限差分 / MGRD 去盲 / DuplexPO 门控
         └──▶ [sarsteer_and_redteam.py] ──▶ SARSteer SVD 零空间正交转向 & AR-01..AR-08 红队 fail-closed 门禁
                                                      │
                                                      ▼
                                        [run_thinker_rl_safety.py] ──▶ JSON 综合审计报告 (overall_passed)
```

## 文件清单与职责

| 文件 | 职责说明 |
| :--- | :--- |
| [`__init__.py`](__init__.py) | 实战营 5 包初始化入口 |
| [`src/__init__.py`](src/__init__.py) | 源码子包初始化入口 |
| [`src/packing_and_masking.py`](src/packing_and_masking.py) | `cu_seqlens` 块对角因果打包、跨样本泄露计数与 `labels = -100` 梯度/注意力分离校验 |
| [`src/rlvr_and_duplexpo.py`](src/rlvr_and_duplexpo.py) | GRPO / Dr.GRPO / DAPO / GSPO / CISPO / SAPO、KL $k_3$ 有限差分、MGRD 反事实去盲与 DuplexPO 关键时间窗 |
| [`src/sarsteer_and_redteam.py`](src/sarsteer_and_redteam.py) | SARSteer SVD 零空间正交安全转向与 `AR-01`～`AR-08` 音频红队 fail-closed 门禁 |
| [`src/run_thinker_rl_safety.py`](src/run_thinker_rl_safety.py) | 离线 CPU CLI 入口，整合全部校验、读取真实反讽音频并产出 JSON 报告 |
| [`tests/__init__.py`](tests/__init__.py) | 测试子包初始化入口 |
| [`tests/test_ws05_smoke.py`](tests/test_ws05_smoke.py) | 6 项严格非循环冒烟测试（`WS05-01`～`WS05-06`） |

## 快速运行与单测验收

在仓库根目录执行（仅需仓库 `.venv`，耗时约 1～2 秒）：

```bash
# 1. 离线 CPU 一键运行实战营 5 并输出 JSON 审计报告
.venv/bin/python workshops/05_thinker_rl_and_safety/src/run_thinker_rl_safety.py --mode cpu-offline

# 2. 运行全部 6 项非循环冒烟测试
.venv/bin/python -m unittest discover -s workshops/05_thinker_rl_and_safety/tests -v
```

## 配套阅读与延伸链接

- 实战营总览：[`workshops/README.md`](../README.md)
- 手册 07 营 5 详解：[HB-07 · 营 5：Thinker 打包隔离、六大 RLVR 优化器、MGRD/DuplexPO 与 SARSteer 安全红队](../../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-05)
- 关联工程手册与接力流水线：[HB-03 · 训练、微调与强化学习配方](../../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)、[`codes/omni_mini/`](../../codes/omni_mini/)
- 对应正文章节：[第 16 章 · 音频大模型机械可解释性：AudioSAE 与 SARSteer 正交安全转向](../../chapters/16_mechanistic-interp-audiosae-steer.md)、[第 23 章 · 双轨音频数据清洗流水线与全模态预训练](../../chapters/23_data-pipelines-omni-pretraining.md)、[第 24 章 · 多模态监督微调（SFT）、防遗忘与离线偏好优化](../../chapters/24_multimodal-sft-offline-preference.md)、[第 25 章 · 音频在线强化学习（上）：策略梯度直觉、KL 估计器与六大 RLVR 优化器](../../chapters/25_audio-online-rl-optimizers.md)、[第 26 章 · 音频在线强化学习（下）：Thinker 四大战场、反事实防作弊与可微奖励边界](../../chapters/26_audio-online-rl-domains.md)、[第 27 章 · 全模态音频安全攻击面、纵深护栏与安全评测](../../chapters/27_audio-llm-safety-guardrails.md)
