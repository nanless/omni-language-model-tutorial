# 实战营 2：编解码听诊、双语 MER 与四红线 CI

🌐 **简体中文** ｜ [English](README_EN.md)

本目录将全书“四条音频评测红线”与“第五合规门禁”落为纯 CPU 可复跑的文件驱动 CI 流水线。所有声学与文本指标均由真实 WAV 探针和锁定归一化器现场计算并落盘 JSON，再交独立审计器核验，既可直接自检，也可审计外部实测 JSON 文件。

## 本营目标

- 使用版本锁定的双边归一化器（`omni-bilingual-norm-v1.0` + SHA-256 指纹）计算中英混说 MER、CER、WER 与逐词 DP diff，防止不同评测轮次间清洗口径漂移。
- 直接在随仓真实 WAV 上测量三类编解码与量化伪影探针：普通话四声 $f_0$ RMSE（单位 cents）、4–8 kHz 擦音能量保留率（`fricative_keep`）与零均值 SI-SDR（dB）。
- 从实测 JSON 校验四条红线（同面板盲听 CMOS、双语 MER/文本留存/`SIM-o`/裁判翻转率、帧移 $\mathrm{RTF}_{\mathrm{hop}}$ 与 TTFA、量化 SER/SI-SDR/擦音/声码器末层精度）及第五合规门禁（四层 SBOM 许可与水印存活）。
- 验证 `AR-01` 反事实遮音听觉失明门禁（区分真听音频与纯文本捷径）、SI-SDR 尺度不变性，以及多说话人匈牙利最优配对 `cpWER` 与 `DER`（`MS / FA / SC`）精确分解。
- 验证红线阻断机制：FP8 Thinker + FP16 声码器候选放行，INT4 声码器叠加许可污染候选被自动拦下。

## 模块数据流

```text
  中英混说参考/假设文本 ──▶ [mer_normalizer.py] (双边锁定归一化 + MER/CER/WER/DP diff) ──┐
                                                                                          ▼
  随仓真实 WAV (四声/人声) ──▶ [acoustic_probes.py] (f0 cents / 4-8 kHz 擦音 / SI-SDR) ──▶ [run_eval_suite.py]
                                                                                          │
                                                                                   落盘实测 JSON
                                                                                          ▼
                                                     [redlines_ci.py] ──▶ 四红线 + 第五门禁审计结论 (approved / blocked)

  遮音对照 / 多说话人对齐 ──▶ [diarization_and_ar01.py] (AR-01 听觉失明门禁 + 匈牙利 cpWER / DER 分解) ──▶ [test_ws02_smoke.py]
```

## 文件清单与职责

| 文件 | 职责说明 |
| :--- | :--- |
| [`__init__.py`](__init__.py) | 实战营 2 包初始化入口 |
| [`src/__init__.py`](src/__init__.py) | 源码子包初始化入口 |
| [`src/mer_normalizer.py`](src/mer_normalizer.py) | `PinnedBilingualNormalizer` 双边锁定文本归一化与中英 MER/CER/WER 逐词 DP diff 计算 |
| [`src/acoustic_probes.py`](src/acoustic_probes.py) | 纯 NumPy 真实 WAV 探针：普通话四声 $f_0$ RMSE（cents）、`4～8 kHz` 擦音保留率与 SI-SDR |
| [`src/diarization_and_ar01.py`](src/diarization_and_ar01.py) | `AR-01` 反事实遮音听觉失明门禁、匈牙利最优配对 `cpWER` 与 `DER`（`MS/FA/SC`）精确分解 |
| [`src/redlines_ci.py`](src/redlines_ci.py) | 文件驱动的四红线 + 第五合规门禁 CI 审计器（同时校验工坊 2.0 pp 与附录 B 1.5 pp 严线） |
| [`src/run_eval_suite.py`](src/run_eval_suite.py) | 命令行入口，支持 `--mode cpu-offline` 实测落盘及 `--metrics-json <path>` 审计外部 JSON |
| [`tests/__init__.py`](tests/__init__.py) | 测试子包初始化入口 |
| [`tests/test_ws02_smoke.py`](tests/test_ws02_smoke.py) | 5 项冒烟测试，覆盖锁定双语归一化与 DP diff、真实 WAV 探针、实测 JSON 四红线 CI、`AR-01` 听觉失明门禁及匈牙利 `cpWER`/`DER` 分解 |

## 快速运行与单测验收

在仓库根目录执行（仅需仓库 `.venv`，耗时约 1 秒）：

```bash
# 1. 零 GPU 离线运行真实 WAV 探针、双语 MER 评测与四红线 CI 审计（退出码 0）
.venv/bin/python workshops/02_codec_eval_and_redlines/src/run_eval_suite.py --mode cpu-offline

# 2. 运行本营全部 5 项单元测试
.venv/bin/python -m unittest discover -s workshops/02_codec_eval_and_redlines/tests -v
```

离线实测会将双语 MER、四声 $f_0$（cents）、4–8 kHz 擦音保留率与 SI-SDR 写入 `measured_redlines_metrics.json`，随后仅从该文件执行四红线与第五合规门禁校验；默认场景下 FP8 Thinker + FP16 声码器候选放行，INT4 声码器叠加 `CC-BY-NC-4.0` 污染候选阻断。

如需独立审计已有评测产物，可直接传入实测文件：

```bash
.venv/bin/python workshops/02_codec_eval_and_redlines/src/run_eval_suite.py --metrics-json <path/to/metrics.json>
```

## 配套阅读与延伸链接

- 实战营总览：[`workshops/README.md`](../README.md)
- 手册 07 营 2 详解：[HB-07 · 营 2：编解码听诊、双语 MER 与四红线 CI](../../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-02)
- 关联工程手册：[HB-01 · 编解码器与音频 Tokenizer](../../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)、[HB-06 · 基准勘误与许可清单](../../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)
- 对应正文章节：[第 6 章 · 流式语音识别核心算法与解码引擎](../../chapters/06_streaming-asr-core-algorithms.md)、[第 8 章 · 语音识别工程实践、词级强制对齐、故障诊断与语音同声传译](../../chapters/08_asr-engineering-alignment-and-st.md)、[第 17 章 · 可插拔流式语音输出接口与神经音频编解码基础](../../chapters/17_pluggable-speech-output-codecs.md)、[第 31 章 · 音频评测原则、四大红线八要素与反刷分工程方法](../../chapters/31_eval-principles-anti-shortcuts.md)
