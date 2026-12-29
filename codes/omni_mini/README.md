# Omni-Mini：6 站有状态纯 NumPy 端到端语音大模型流水线（`codes/omni_mini/`）

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回项目主页](../../README.md)** · **[40 套 v3 独立核](../kernels/README.md)** · **[10 套单卡配方](../recipes/README.md)** · **[18 套微玩具](../toys/README.md)** · **[5 营实战营](../../workshops/README.md)**

本目录实现全书 v3.0 的 **6 站有状态纯 NumPy 端到端全模态语音流水线（`S01`–`S06`）**。整个流水线仅依赖 Python 3.10+ 标准库与 `numpy>=1.26`，无须 GPU、模型权重或网络连接，在几秒内串通从时钟漂移补偿与降噪、词级对齐与 Audio-Zoom 复听、全双工 900 ms 抢话打断回滚、防失明打包与 MGRD 强化学习、SARSteer 安全护栏与潜空间水印，直至失败关闭毕业门禁的全链路工程状态。

## 6 站数据流与产物传递

`run_journey()` 在指定输出目录 `out_dir` 中按顺序执行各站；若仅指定单站或区间（如 `--station S03` 或 `--station S02..S04`），编排器 [`__init__.py`](__init__.py) 会自动补跑缺失的前置站点，确保状态 JSON 与音频产物完整衔接：

```text
s01_listen_clear.py ──▶ s01_state.json + s01_clean.wav
        │
        ├──▶ s02_understand_and_zoom.py ──▶ s02_state.json
        │            │
        │            ▼
        ├──▶ s03_duplex_and_rollback.py ──▶ s03_state.json + s03_duplex_stereo.wav
        │            │
        │            ▼
        │    s04_train_without_blindness.py ──▶ s04_state.json
        │            │
        ├────────────┴──▶ s05_safety_guardrails.py ──▶ s05_state.json + s05_watermarked.wav
        │
        └──────────────▶ s06_eval_graduation_gate.py ──▶ omni_mini_graduation_report.json
```

## 6 站模块清单

| 站点 | 模块文件 | 读取前置状态 | 写出状态与音频产物 | 核心机制与验收指标 |
|---|---|---|---|---|
| `S01` | [`s01_listen_clear.py`](s01_listen_clear.py) | 随仓真实母源 / 内置激励 | `s01_state.json`、`s01_clean.wav` | 62.5 ppm 双晶振 SRO 时钟漂移补偿 + WOLA Wiener 降噪与 SI-SDR 改善 |
| `S02` | [`s02_understand_and_zoom.py`](s02_understand_and_zoom.py) | `s01_state.json` | `s02_state.json` | CTC 词级强制对齐、3D TMRoPE 时间锚定与 12.5→100 Hz Audio-Zoom 局部复听 |
| `S03` | [`s03_duplex_and_rollback.py`](s03_duplex_and_rollback.py) | `s01_state.json`、`s02_state.json` | `s03_state.json`、`s03_duplex_stereo.wav` | 900 ms 抢话打断、NLMS AEC 回声抑制、VAP 轮次预测、已播毫秒账本与 DeltaNet 快照回滚 |
| `S04` | [`s04_train_without_blindness.py`](s04_train_without_blindness.py) | `s03_state.json` | `s04_state.json` | 多模态 Varlen `cu_seqlens` 打包、`labels=-100` 梯度隔离、KL $k_3$ 与 MGRD 反事实遮音门控 |
| `S05` | [`s05_safety_guardrails.py`](s05_safety_guardrails.py) | `s01_state.json`、`s04_state.json` | `s05_state.json`、`s05_watermarked.wav` | SARSteer SVD 零空间正交安全转向、QIM 潜空间盲水印与 ASVspoof `min-tDCF` 门禁 |
| `S06` | [`s06_eval_graduation_gate.py`](s06_eval_graduation_gate.py) | `s01`–`s05` 全部 JSON 与 3 段 WAV | `omni_mini_graduation_report.json` | 失败关闭（Fail-Closed）毕业门禁：汇总 5 站账本、音频完整性与四条评测红线 |

## 与 `omni_lab.py workshop journey` 联动运行

推荐使用统一语义 CLI [`scripts/omni_lab.py`](../../scripts/omni_lab.py) 的 `workshop journey` 子命令查看全线站点规划、一键实跑全部 6 站，或定点重跑任意子区间并保留磁盘产物：

```bash
# 1. 查看 6 站 Omni-Mini 与 5 座实战营的贯通路线图（零写入）
.venv/bin/python scripts/omni_lab.py workshop journey

# 2. 一键实跑 S01..S06 全程并输出 JSON 毕业报告（默认写入系统临时目录）
.venv/bin/python scripts/omni_lab.py workshop journey --run

# 3. 定点运行指定站点或区间（缺失前置站将自动补跑），并持久化产物至指定目录
.venv/bin/python scripts/omni_lab.py workshop journey --run --station S03 --out /tmp/omni_mini_demo
.venv/bin/python scripts/omni_lab.py workshop journey --run --station S01..S06 --out /tmp/omni_mini_full --json

# 4. 运行 Omni-Mini 与实战营 5 的联合单元测试
.venv/bin/python -m unittest tests/test_omni_mini_and_ws05.py -v
```
