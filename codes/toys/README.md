# 14 套单文件（≤ 120 行）可听崩塌微玩具

🌐 **简体中文** ｜ [English](README_EN.md)

本目录提供 14 套零 GPU、单文件自包含的音频崩塌微实验。每套脚本严格控制在 **120 行以内**，只依赖 Python 3.10+ 标准库与 `numpy>=1.26`（不依赖 `cli_runner.py`、`matplotlib` 或 `torch`），即使单独复制到仓库外也能运行。

## 10 秒快速上手

```bash
# 仅需安装 numpy（或 pip install -e .）
pip install "numpy>=1.26"

# 通过统一入口列出或运行微玩具
python3 scripts/omni_lab.py toy list
python3 scripts/omni_lab.py toy 02
python3 scripts/omni_lab.py toy 02 --in /path/to/your_voice.wav --out /tmp/my_toy02
python3 scripts/omni_lab.py toy 02 --student

# 也可直接单独执行任意单文件脚本
python3 codes/toys/toy02_rvq_metal.py --out /tmp/toy02_demo
```

默认情况下，各微玩具按以下优先级自动寻找真实母源 WAV，脱离仓库时自动回退到内置激励波形：

1. 用户显式传入的 `--in <wav>`（自动转为 16 kHz 单声道处理）；
2. [`assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav`](../../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（随仓 Audio Pack v2 3.20 s Hero Clip 优先；`toy03` 优先普通话四声母源 `zh_four_tones.wav`）；
3. [`assets/audio/real_voice/downloaded/`](../../assets/audio/real_voice/downloaded/) 随仓真实人声与咖啡馆噪声母源。

同组输出的所有 A/B 对照 WAV 均采用 **`-18 dBFS` 共享增益 + 15 ms 淡入淡出**（严格保留组内真实响度对比且避免削波爆音），终端同步输出 ASCII 频谱/包络/时间轴诊断图与红绿灯量化指标。

## 14 套微玩具与学生 TODO 对照表

| 编号 | 脚本文件 | 关联章节 | 可听崩塌机制对照 | `--student` 对接题目与函数 |
|---|---|---|---|---|
| `01` | `toy01_aliasing_stft.py` | 第 0 章 | 混叠怪音 + STFT 4 ms vs 128 ms 测不准拖尾 | `E00-04` · `ch00/student/stubs.py::todo_e00_04_wola_envelope` |
| `02` | `toy02_rvq_metal.py` | 第 3 章 | RVQ Q=1 金属电音 vs Q=4 清晰 + 160 ms 硬切喀哒声 | `E03-08` · `ch03/student/stubs.py::todo_e03_08_rvq_loop` |
| `03` | `toy03_tonal_collapse.py` | 第 3 章 | 语义粗量化压平普通话四声 $f_0$ | `E03-03` · `ch03/student/stubs.py::todo_e03_03_vq_ste_step` |
| `04` | `toy04_ctc_collapse.py` | 第 4 章 | CTC 贪心塌缩 vs 前向 DP 边际和 + 静音复读幻觉 | `E04-02` · `ch05/student/stubs.py::todo_e05_02_ctc_prefix_marginal` |
| `05` | `toy05_cfg_overshoot.py` | 第 5/8 章 | OT-CFM CFG w=1 发闷 vs w=3 甜点 vs w=8 过冲削波 | `E08-05` · `ch08/student/stubs.py::todo_e08_05_dual_cfg` |
| `06` | `toy06_delay_desync.py` | 第 6 章 | 多流 Delay Pattern 错位重影 vs 正确阶梯延迟 | `E06-02` · `ch04/student/stubs.py::todo_e04_02_delay_grid_and_causality` |
| `07` | `toy07_duplex_collision.py` | 第 9 章 | 双声道全双工：式 (9-5) 动态判定回馈 HOLD vs 抢话 YIELD | `E09-06` · `ch11/student/stubs.py::todo_e11_06_overlap_discrimination` |
| `08` | `toy08_data_collapse.py` | 第 11 章 | 8 代有限样本重采样合成塌缩 vs 50% 真人兜底 | `E11-06` · `ch09/student/stubs.py::todo_e09_06_collapse_evolution` |
| `09` | `toy09_grpo_chanting.py` | 第 13 章 | GRPO 唯 WER 刷分念经 vs 韵律+KL 护栏（真实对照音频） | `E13-01` · `ch10/student/stubs.py::todo_e10_11_grpo_group_advantage` |
| `10` | `toy10_int4_vocoder_buzz.py` | 第 14 章 | 声码器离群通道逐张量 INT4 擦音归零 vs 逐通道/FP32 尾层 | `E14-07` · `ch13/student/stubs.py::todo_e13_07_hetero_quant_sqnr` |
| `11` | `toy11_spatial_comb_se.py` | 第 18 章 | 过度降噪空洞失真（Oracle 噪声谱基线）+ 2 ms 双麦梳状滤波金属腔 | `E18-12` · `ch15/student/stubs.py::todo_e15_12_comb_filter_metrics` |
| `12` | `toy12_watermark_wash.py` | 第 16 章 | 4-Stage 神经 Codec 洗白高频水印 vs 低频潜空间脏纸盲检 | `E16-02` · `ch17/student/stubs.py::todo_e17_02_compute_snr_db` |
| `13` | `toy13_sarcasm_audio_blind.py` | 第 7 章 | 副语言反讽 vs Audio-Blind 纯文本失明（实时 $f_0$/停顿/气声反转） | `E07-01` · `ch07/student/stubs.py::todo_e07_01_symmetric_infonce` |
| `14` | `toy14_eval_trap_norm_simr.py` | 第 15 章 | 评测三大陷阱：单边归一化幽灵 WER / 静音复读 >100% / SIM-r 染色反转 | `E15-01` · `ch14/student/stubs.py::todo_e14_01_levenshtein_wer_cer` |

## 配合学生填坑验收

1. 运行 `python3 scripts/omni_lab.py toy 06 --student` 先听未修复前的错位重影崩塌音，并查看终端指出的 `stubs.py` 文件路径与函数名；
2. 补全对应的 `todo_*` 函数；
3. 运行 `python3 scripts/omni_lab.py check E06-02` 或 `python3 scripts/omni_lab.py check --progress` 查看全书 48 题完成进度。
