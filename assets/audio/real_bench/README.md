# 真实世界音频基准真声库（`assets/audio/real_bench/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录存放 v3.0 全书 **120 段真实基准 Ogg/Opus 音频**（总计 `2,327,089 B` ≈ `2.22 MiB`），按 `part1/`（60 段）与 `part2/`（60 段）分目录收纳，全部登记在唯一清单 [`MANIFEST_REAL.json`](MANIFEST_REAL.json) 与波形峰值索引 [`audio_peaks_opus.json`](audio_peaks_opus.json) 中。本目录与第二代 WAV 资产包 [`assets/audio/v2/`](../v2/README.md) 保持严格物理隔离，互不混编。

## 核心技术规格与工程契约

- **容器与编码**：全部 120 段均为 `48 kHz Ogg/Opus`（`OggS` + `OpusHead` 魔数校验），包含 **105 段单声道**（`24 / 32 kbps`）与 **15 段立体声**（`48 / 64 kbps`，含 `rb_t6` 全双工左用户/右助手双轨及 `rb_t5`/`rb_add_06` 空间对照）。
- **共享导出增益红线**：全部 120 段划分为 **20 个共享增益对照实验组**；目标响度 `-18.0 dBFS`、峰值上限 `<= 0.85`，同 `group_id` 成员严格共用唯一 `export_gain`（组内极差 `<= 1e-6`），禁止逐文件峰值归一化或独立 `loudnorm` 掩盖真实响度与失真差异。
- **许可白名单与分层**：120 段全部源自公开域或宽松许可的真实录音母源及其确定性 DSP 对照，由守卫程序硬性拦截 `SPDX=NONE`、`CC BY-NC-ND` 与 `LDC`：
  - Public Domain / Public Domain Mark 1.0（`Public-Domain-Mark-1.0` 45 段 + `CC-PDM-1.0` 40 段 + `Public-Domain` 1 段）：共 **86 段**；
  - `CC0-1.0`：共 **16 段**；
  - `CC-BY-3.0`（8 段）与 `CC-BY-4.0`（2 段）：共 **10 段**；
  - CWRU 公开学术轴承数据集（`CWRU-Public-Academic`）：**1 段**；
  - 上述公开许可之间的多源混音组合（`CC-PDM-1.0 AND CC0-1.0` 等）：共 **7 段**。
- **波形峰值索引**：[`audio_peaks_opus.json`](audio_peaks_opus.json) 索引全部 **120 段** Opus 音频，每条记录绑定精确 `sha256` 及 `num_bins = 160` 柱 `[0..100]` 整数波形峰值，供离线静态课程站与浏览器播放器零解码渲染波形进度条。

## 20 个共享增益实验组清单

| 组 ID | 段数 | 共享 `export_gain` | 教学与基准对照主题 |
| :--- | ---: | ---: | :--- |
| `golden_bundle` | 2 | `0.961442` | 贯通全书核心锚点（中文双语者多句朗读 + 英文会议对话） |
| `rb_add_01` | 2 | `1.011648` | 汉语普通话四声与真实粤语词典九声六调方言对照 |
| `rb_add_02` | 2 | `0.839468` | 流匹配/神经声码器平滑与高频梳状伪影 vs 真人原声对照 |
| `rb_add_03` | 2 | `0.866462` | 跨语种（中→英）谱包络音色保持与韵律迁移对照 |
| `rb_add_04` | 2 | `0.962913` | 局部 120 ms 时间窗扩频水印与 `16 kbps Opus` 重压存活对照 |
| `rb_add_05` | 2 | `0.676305` | 120 BPM 真实陶鼓音画同步 `0 ms` vs `+250 ms` DeSync 半拍错位 |
| `rb_add_06` | 2 | `0.968135` | 双耳立体声→单声道塌陷与音乐 `+3` 半音转调提速对照 |
| `rb_m1` | 7 | `0.633105` | Codec 码率（宽带/`12k`/`6k`）、帧率（`50 Hz` vs `12.5 Hz`）与相位坍缩 |
| `rb_m2` | 6 | `0.539225` | 极低码率 RVQ 码本层数 $Q=1/2/4/8$ 逐级重建与四声坍缩探针 |
| `rb_t0` | 12 | `0.955112` | `Vol.0` 声学物理与前端离散化基础对照 |
| `rb_t1` | 12 | `0.836235` | ASR 难例压测（含语码切换 `rb_t1_02`、强混响 `rb_t1_07` 等） |
| `rb_t2` | 6 | `0.869503` | 说话人日志、多语者重叠抢话与声纹信道对照 |
| `rb_t3` | 8 | `1.089788` | 通用声景、乐器声学、生物声学与工业轴承振动对照 |
| `rb_t4` | 7 | `0.830320` | 副语言、语调反讽、重音移位与非言语事件对照 |
| `rb_t5` | 10 | `0.829398` | 多跳推理、双耳方位定位（立体声 `48 kbps` × 4）与全模态场景理解 |
| `rb_t6` | 10 | `0.952420` | 全双工立体声 `64 kbps`（`Ch0=用户 / Ch1=助手`）：附和、插话、停顿与回声 |
| `rb_t7` | 5 | `0.684519` | RL 防听觉失明反事实遮音/声调消融与良性安全急救防误拒对照 |
| `rb_t8` | 9 | `0.794476` | 语音前端增强、RIR 混响、AEC 残余回声、`62.5 ppm` 时钟漂移与 VAD/KWS |
| `rb_t9` | 7 | `0.591107` | 目标说话人提取（TSE）注册/混音/纯净三联对照与长窗边界切换 |
| `rb_t10` | 7 | `0.820353` | 伪造检测声码器边界、扩频水印抗重压与双源音乐人声分离对照 |

## 自动化守卫（Guard `N-05`）

运行 [`scripts/audit_audio_real_bench.py`](../../../scripts/audit_audio_real_bench.py) 可在纯 Python 标准库下一次性核验 6 道硬门禁：包括 `MANIFEST_V2.json` 物理隔离、120 文件存在性与 SHA-256/字节长度、Ogg/Opus 文件头魔数、许可白名单、20 组共享增益不变式、`audio_peaks_opus.json` 160 柱校验，以及 **120/120 正文与交互工具零孤儿引用覆盖**：

```bash
.venv/bin/python scripts/audit_audio_real_bench.py
.venv/bin/python scripts/audit_audio_real_bench.py --json
```

## 关联入口

- 清单与波形峰值文件：[`MANIFEST_REAL.json`](MANIFEST_REAL.json)、[`audio_peaks_opus.json`](audio_peaks_opus.json)
- 平行 WAV 资产包：[`assets/audio/v2/README.md`](../v2/README.md)
- 第三方许可归属总表：[`THIRD_PARTY.md`](../../../THIRD_PARTY.md)
