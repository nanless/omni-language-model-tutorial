# 18 套单文件（≤ 120 行）可听崩塌微玩具

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回项目主页](../../README.md)** · **[40 套 v3 独立核](../kernels/README.md)** · **[6 站 Omni-Mini](../omni_mini/README.md)** · **[5 营实战营](../../workshops/README.md)** · **[38 册独立题解](../../exercises/README.md)**

本目录提供 **18 套**零 GPU、单文件自包含的音频崩塌微实验（`toy01`–`toy18`）。每套脚本严格控制在 **120 行以内**，只依赖 Python 3.10+ 标准库与 `numpy>=1.26`（不依赖 `cli_runner.py`、`matplotlib` 或 `torch`），即使单独复制到仓库外也能运行。

## 10 秒快速上手与故障注入参数

```bash
# 仅需安装 numpy（或 pip install -e .）
pip install "numpy>=1.26"

# 通过统一入口列出或运行微玩具
python3 scripts/omni_lab.py toy list
python3 scripts/omni_lab.py toy 02
python3 scripts/omni_lab.py toy 02 --in /path/to/your_voice.wav --out /tmp/my_toy02
python3 scripts/omni_lab.py toy 02 --student

# 直接执行单文件脚本：故障注入（--break）与自检断言（--verify）
python3 codes/toys/toy02_rvq_metal.py --out /tmp/toy02_demo
python3 codes/toys/toy02_rvq_metal.py --break rvq_q1 --out /tmp/toy02_break
python3 codes/toys/toy15_audio_zoom_and_mgrd_rl.py --break no_zoom --verify
python3 codes/toys/toy18_deltanet_rollback_and_transport.py --verify
```

全部 **18/18** 套微玩具统一支持以下 CLI 参数：

- `--in <wav>`：指定本地音频（自动转为 16 kHz 单声道处理）；未指定时依次回退至 Audio Pack v2 3.20 s Hero Clip [`assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav`](../../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（`toy03` 优先 `zh_four_tones.wav`）、[`assets/audio/real_voice/downloaded/`](../../assets/audio/real_voice/downloaded/) 真实母源，以及脱离仓库时的内置激励波形。
- `--out <dir>`：指定输出 A/B 对照 WAV 的目录；同组 WAV 均采用 **`-18 dBFS` 共享增益 + 15 ms 淡入淡出**，保留组内真实响度对比并避免削波爆音，同时在终端打印 ASCII 频谱/包络/时间轴诊断图与量化指标。
- `--break [MODE]`：故障注入开关。省略 `MODE` 时触发默认首要失效模式，显式传入具体模式名（如 `rvq_q1`、`no_zoom`、`turn_collision`、`naive_ablation`、`tcp_rto`）可定点复现对应工程崩塌，便于对照修复前后的听感与量化指标。
- `--verify`：运行内置非循环数值与声学断言自检（通过返回码 `0`，异常返回非零），可直接接入教学验收与自动化回归测试。
- `--student`：切换至学生填空联动模式（`toy01`–`toy14` 对接 `codes/chapters/ch*/student/stubs.py` 内的 `todo_*` 桩函数；`toy15`–`toy18` 运行 v3 专题对比与自检路径）。

## 18 套微玩具、v3 章节与习题对照表

下表按 `scripts/book_manifest.json` 现行 `micro_toys` 登记全量列出 **18 套微玩具**的 v3.0 关联章节、现役题号（括注底层兼容包 legacy stub ID）、故障模式与学生桩映射：

| 编号 | 脚本文件 | v3.0 章节 | 可听崩塌机制对照 | v3 现役题号（底层 legacy ID）与学生桩 | `--break` 模式 |
|---|---|---|---|---|---|
| `01` | [`toy01_aliasing_stft.py`](toy01_aliasing_stft.py) | `Ch00b` / `Ch02` | 混叠怪音 + STFT 4 ms vs 128 ms 测不准拖尾 | `E02-02`（`E00-04`）· `ch00/student/stubs.py::todo_e00_04_wola_envelope` | `aliasing`, `stft_128ms`, `stft_4ms` |
| `02` | [`toy02_rvq_metal.py`](toy02_rvq_metal.py) | `Ch17` | RVQ `Q=1` 金属电音 vs `Q=4` 清晰 + 160 ms 硬切喀哒声 | `E17-04`（`E03-08`）· `ch03/student/stubs.py::todo_e03_08_rvq_loop` | `rvq_q1`, `hardcut_160ms` |
| `03` | [`toy03_tonal_collapse.py`](toy03_tonal_collapse.py) | `Ch17` | 语义粗量化压平普通话四声 $f_0$ | `E17-02`（`E03-03`）· `ch03/student/stubs.py::todo_e03_03_vq_ste_step` | `f0_flat` |
| `04` | [`toy04_ctc_collapse.py`](toy04_ctc_collapse.py) | `Ch06` | CTC 贪心塌缩 vs 前向 DP 边际和 + 静音复读幻觉 | `E06-02`（`E04-02` / `E05-02`）· `ch05/student/stubs.py::todo_e05_02_ctc_prefix_marginal` | `greedy_blank`, `silence_loop` |
| `05` | [`toy05_cfg_overshoot.py`](toy05_cfg_overshoot.py) | `Ch35` / `Ch36` | OT-CFM 流匹配 CFG `w=1` 发闷 vs `w=3` 甜点 vs `w=8` 过冲削波 | `E36-03`（`E08-05`）· `ch08/student/stubs.py::todo_e08_05_dual_cfg` | `cfg_w1`, `cfg_w8` |
| `06` | [`toy06_delay_desync.py`](toy06_delay_desync.py) | `Ch12` | 多流 Delay Pattern 错位重影 vs 正确阶梯延迟 | `E12-02`（`E06-02` / `E04-02`）· `ch04/student/stubs.py::todo_e04_02_delay_grid_and_causality` | `desync`, `non_causal` |
| `07` | [`toy07_duplex_collision.py`](toy07_duplex_collision.py) | `Ch18` | 双声道全双工：动态判定回馈 HOLD vs 抢话 YIELD | `E18-06`（`E09-06` / `E11-06`）· `ch11/student/stubs.py::todo_e11_06_overlap_discrimination` | `naive_vad` |
| `08` | [`toy08_data_collapse.py`](toy08_data_collapse.py) | `Ch23` | 8 代有限样本重采样合成塌缩 vs 50% 真人样本保底 | `E23-06`（`E11-06` / `E09-06`）· `ch09/student/stubs.py::todo_e09_06_collapse_evolution` | `pure_synth` |
| `09` | [`toy09_grpo_chanting.py`](toy09_grpo_chanting.py) | `Ch25` | GRPO 唯 WER 刷分念经 vs 韵律+KL 护栏（真实对照音频） | `E25-04`（`E13-02` / 桩 `E10-11`）· `ch10/student/stubs.py::todo_e10_11_grpo_group_advantage` | `wer_only` |
| `10` | [`toy10_int4_vocoder_buzz.py`](toy10_int4_vocoder_buzz.py) | `Ch22` | 声码器离群通道逐张量 INT4 擦音归零 vs 逐通道/FP32 尾层 | `E22-07`（`E14-07` / `E13-07`）· `ch13/student/stubs.py::todo_e13_07_hetero_quant_sqnr` | `per_tensor_int4` |
| `11` | [`toy11_spatial_comb_se.py`](toy11_spatial_comb_se.py) | `Ch37` | 过度降噪空洞失真（Oracle 噪声谱基线）+ 2 ms 双麦梳状滤波金属腔 | `E37-05`（`E18-12` / `E15-12`）· `ch15/student/stubs.py::todo_e15_12_comb_filter_metrics` | `over_se`, `comb_2ms` |
| `12` | [`toy12_watermark_wash.py`](toy12_watermark_wash.py) | `Ch28` | 4-Stage 神经 Codec 洗白高频水印 vs 低频潜空间脏纸盲检 | `E28-02`（`E16-08` / 桩 `E17-02`）· `ch17/student/stubs.py::todo_e17_02_compute_snr_db` | `hf_wash` |
| `13` | [`toy13_sarcasm_audio_blind.py`](toy13_sarcasm_audio_blind.py) | `Ch11` | 副语言反讽 vs Audio-Blind 纯文本失明（$f_0$/停顿/气声反转） | `E11-01`（`E01-11` / 桩 `E07-01`）· `ch07/student/stubs.py::todo_e07_01_symmetric_infonce` | `audio_blind` |
| `14` | [`toy14_eval_trap_norm_simr.py`](toy14_eval_trap_norm_simr.py) | `Ch31` | 评测三大陷阱：单边归一化幽灵 WER / 静音复读 >100% / `SIM-r` 反转 | `E31-01`（`E15-01` / `E14-01`）· `ch14/student/stubs.py::todo_e14_01_levenshtein_wer_cer` | `asym_norm`, `silence_loop`, `simr_inversion` |
| `15` | [`toy15_audio_zoom_and_mgrd_rl.py`](toy15_audio_zoom_and_mgrd_rl.py) | `Ch15` / `Ch26` | Audio-Zoom 12.5 Hz 漏瞬态 vs 100 Hz 检出 + MGRD 反事实遮音门控 | `E26-02`（`E13-06` / `E10-16`；v3 独立专题自检） | `no_zoom`, `no_mgrd_gate` |
| `16` | [`toy16_tmrope_ruler_scale.py`](toy16_tmrope_ruler_scale.py) | `Ch12` | 3D TMRoPE 标尺尺度：6.40 s 毫米尺 vs 112.52 h 公里尺与轮次碰撞 | `E12-10`（`vol2_v3_exercises`；v3 独立专题自检） | `turn_collision`, `wrong_base` |
| `17` | [`toy17_audiosae_sarsteer_defense.py`](toy17_audiosae_sarsteer_defense.py) | `Ch16` / `Ch27` | AudioSAE 残差保留干预 + SARSteer 正交安全转向防误伤良性应急语音 | `E16-03`（`E07-16`；v3 独立专题自检） | `naive_ablation`, `l1_shrink` |
| `18` | [`toy18_deltanet_rollback_and_transport.py`](toy18_deltanet_rollback_and_transport.py) | `Ch12` / `Ch18` / `Ch22` | DeltaNet 8 快照打断回滚（96 MiB/路）+ WebRTC vs TCP 600 ms 黑洞 | `E12-08`（`E06-16` / `E04-16`；v3 独立专题自检） | `no_snapshot`, `tcp_rto` |

## 配合学生填坑验收

1. 运行 `python3 scripts/omni_lab.py toy 06 --student` 先听未修复前的错位重影崩塌音，并查看终端指出的 `stubs.py` 文件路径与函数名；
2. 补全对应的 `todo_*` 函数；
3. 运行 `python3 scripts/omni_lab.py check E12-02` 或 `python3 scripts/omni_lab.py check --progress` 查看全书 48 道学生填空任务完成进度；
4. 运行 `python3 scripts/omni_lab.py toy 15 --verify` 等命令复核 `toy15`–`toy18` 的 v3 专题反例与修复断言。
