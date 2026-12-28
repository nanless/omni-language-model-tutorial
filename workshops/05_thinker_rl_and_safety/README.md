# 实战营 5：Thinker 打包隔离、六大 RLVR 优化器、MGRD/DuplexPO 与 SARSteer 安全红队

本实战营聚焦全模态 Thinker 后训练（SFT/RLVR）与安全上线前的最后一道数学门禁。全部模块仅依赖 Python 标准库与 NumPy，在纯 CPU 离线环境下 2 秒内完成端到端数值验证，并与 `codes/omni_mini/` 六站式有状态流水线无缝衔接。

## 本营目标

- 验证变长样本打包（`cu_seqlens` 块对角因果掩码）与逐样本独立前向的数值等价性（误差 $< 10^{-12}$），量化忘记隔离时的跨样本注意力泄露对数，并核对 `labels = -100` 对音频前缀的“梯度严格为零但注意力严格为正”隔离契约。
- 实现并核验六大 RLVR 优化器（GRPO / Dr.GRPO / DAPO / GSPO / CISPO / SAPO）与 Schulman 无偏正定 $k_3$ KL 估计子的解析梯度和中心有限差分一致性。
- 验证 MGRD 反事实探针剥离文本捷径盲答样本的奖励分解，以及 DuplexPO 全双工关键时间窗的精准帧级梯度门控。
- 实现基于经济 SVD 零空间投影的 SARSteer 正交安全转向向量，验证高维正交误差 $< 10^{-12}$ 与良性误拒率 `0%`。
- 执行 `AR-01` 至 `AR-08` 全套音频反盲与红队 fail-closed 审计，并对接随仓真实反讽语音 `sarcasm_zh_ironic.wav` / `sarcasm_zh_sincere.wav` 及 `codes/omni_mini` S04–S06 状态账本。

## 文件清单与职责

| 文件 | 职责说明 |
| :--- | :--- |
| [`src/packing_and_masking.py`](src/packing_and_masking.py) | `cu_seqlens` 块对角因果打包、跨样本泄露计数与 `labels = -100` 梯度/注意力分离校验 |
| [`src/rlvr_and_duplexpo.py`](src/rlvr_and_duplexpo.py) | GRPO / Dr.GRPO / DAPO / GSPO / CISPO / SAPO、KL $k_3$ 有限差分、MGRD 反事实去盲与 DuplexPO 关键时间窗 |
| [`src/sarsteer_and_redteam.py`](src/sarsteer_and_redteam.py) | SARSteer SVD 零空间正交安全转向与 `AR-01`–`AR-08` 音频红队 fail-closed 门禁 |
| [`src/run_thinker_rl_safety.py`](src/run_thinker_rl_safety.py) | 离线 CPU CLI 入口，整合全部校验、读取真实反讽音频并产出 JSON 报告 |
| [`tests/test_ws05_smoke.py`](tests/test_ws05_smoke.py) | 6 项严格非循环冒烟测试（`WS05-01`–`WS05-06`） |

## 快速运行与单测验收

```bash
# 1. 离线 CPU 一键运行实战营 5 并输出 JSON 审计报告
.venv/bin/python workshops/05_thinker_rl_and_safety/src/run_thinker_rl_safety.py --mode cpu-offline

# 2. 运行全部 6 项非循环冒烟测试
.venv/bin/python -m unittest discover -s workshops/05_thinker_rl_and_safety/tests -v
```
