<a id="top"></a>

# 试听资产核对与配对盲听记录

[English](#english) · [回到课程站导读](../chapters/00_overview.md)

## 先核对信号

在仓库根目录运行以下命令。无须声卡或网络，脚本只读文件。试听前请调低设备音量。没有音频设备时，可按每段的文字说明、时间窗和信号测量复算。

```sh
.venv/bin/python scripts/audit_audio_inventory.py
.venv/bin/python scripts/audit_audio_inventory.py --json
.venv/bin/python scripts/build_audio_pack_v2.py --check
.venv/bin/python scripts/audit_audio_v2.py
.venv/bin/python scripts/audit_audio_real_bench.py
```

- 全仓随仓交付 **162 段 16 kHz、16 位 PCM WAV**（18 段母源 + 9 段 LibriVox + 112 段对照 + 23 段 Audio Pack v2）与 **120 段真实基准 Ogg/Opus**（20 个共享增益组），按来源分为五层：
  1. **18 段真实音频母源**位于 [`assets/audio/real_voice/downloaded/`](../assets/audio/real_voice/downloaded/speech_sources.json)，含 10 段中英文真实人声与 8 段环境/音乐/鸟鸣/工业轴承场景，合计 `2,324,312` 字节（约 `2.22 MiB`），完整保留各自原始许可与 SHA-256，详表见 [`THIRD_PARTY.md`](../THIRD_PARTY.md) §1.2；
  2. **9 段独立 LibriVox 真人朗读切片**（[录音清单](../assets/audio/real_voice/MANIFEST.json)，Public Domain Mark 1.0，每段 2.4 s，合计 `0.66 MiB`），单段独立截取并调过电平，请按录音与原件的关系核对来源，不用不同切片的响度推断模型优劣；
  3. **18 套共 112 段共享增益对照 WAV**（其中 108 段基于真实母源确定性加工，4 段为纯物理扫频/呼吸音机制演示，共 36 组共享 `export_gain`），按主题内嵌于正文、研究手册、延伸专题与习题册；每组的 `export_gain` 表示整组导出的固定倍数，章内有多组时组间不保证电平可比；要验证增益确实施加到导出前的波形，请运行对应生成器的 `--check`，再用 `--guide` 查看同源对照；
  4. **23 段 Audio Pack v2 专项 WAV**（[`assets/audio/v2/`](../assets/audio/v2/README.md)）：清单 [`MANIFEST_V2.json`](../assets/audio/v2/MANIFEST_V2.json) 共索引 **37 段**音频（含只读复用上述 14 段真实公开母源、4 段基于公开母源的确定性衍生 WAV 与 19 段离线可控教学合成对照轨 `controlled_tts_demo`，不得冒充真人录音），统一遵循 `-18.0 ± 1.5 dBFS` 共享增益与 15 ms 淡入淡出契约，供微玩具、实战营与 **9 枚含音频交互工具**（14 枚活跃浏览器工具中的 9 枚，其中 8 枚内置 Audio Pack v2 听诊条）直接听诊，由 `scripts/build_audio_pack_v2.py --check` 与 `scripts/audit_audio_v2.py` 独立核验；
  5. **120 段真实基准 Ogg/Opus 真声库**（[`assets/audio/real_bench/MANIFEST_REAL.json`](../assets/audio/real_bench/MANIFEST_REAL.json) 与波形峰值索引 [`audio_peaks_opus.json`](../assets/audio/real_bench/audio_peaks_opus.json)，合计 `2,327,089` 字节、约 `2.22 MiB`）：覆盖 **20 个共享增益组**，严格与 `MANIFEST_V2.json` 物理隔离，统一遵循 `-18.0 dBFS` 目标 RMS、线性峰值上限 `0.85` 与同组 `max(export_gain) - min(export_gain) <= 1e-6` 共享增益契约；由 Guard `N-05`（`scripts/audit_audio_real_bench.py`）执行 **120/120 零孤儿引用守卫**、Ogg/Opus 魔数校验、160-bin 峰值摘要对齐与禁止再分发许可拦截（排除 `SPDX=NONE`、`CC BY-NC-ND`、`LDC`）。
- 全仓 162 段 WAV 与 120 段 Opus 在每座离线静态课程站共渲染 **416 个** `<audio>` 播放器（禁用 `autoplay` 并配音量提示）。`audit_audio_inventory.py` 负责校验 18 套 112 段对照 WAV 与 9 段独立 LibriVox 切片共 **121 段**；18 段母源由 `speech_sources.json`、`scene_sources.json` 与 `THIRD_PARTY.md` 锁定 SHA-256，23 段 Audio Pack v2 由 `audit_audio_v2.py` 独立核验，120 段 Opus 由 `audit_audio_real_bench.py` 独立核验；[手册 05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md) 的 16 段准入计划单列，不计入这 162 段随仓 WAV。

这 121 段受审 WAV（以及 18 段真实母源）均为 16 kHz、16 位 PCM。正文第 18～19 章（底层兼容目录 `ch11`）的两个声道依次为用户和系统，正文第 37 章（底层兼容目录 `ch15`）依次为左耳和右耳。校验包括整文件 SHA-256、帧数、时长、采样格式、分声道峰值与均方根。电平按 32768 为满幅换算。`ch00` 的清单保留两位小数，允许 0.006 dB 的舍入及量化误差，其余包允许 0.002 dB。PCM 摘要另列，可发现文件头不同但样本一致的情形。

### 18 套章节音频清单权威入口（v3.0 现行章节号与底层兼容目录对照）

以下按 **v3.0 现行 44 章正文编号**列出全部 18 套（共 112 段：108 段基于真实母源确定性加工 + 4 段纯物理扫频/呼吸音机制演示）章节对照 WAV 及其保留不变的底层兼容包 `codes/chapters/chXX/` 清单入口：

| v3.0 现行主落章 | 底层兼容包清单（`MANIFEST.json`） | WAV 段数 | 主要真实母源（`assets/audio/real_voice/downloaded/`） |
|---|---|---:|---|
| 第 0 章 / 第 2 章（前哨 `00a` 与声学基础） | [`codes/chapters/ch00/audio/MANIFEST.json`](../codes/chapters/ch00/audio/MANIFEST.json) | 4 | `zh_female_clean.wav` |
| 第 2 章（音频物理与经典特征） | [`codes/chapters/ch02/audio/MANIFEST.json`](../codes/chapters/ch02/audio/MANIFEST.json) | 6 | `zh_female_clean.wav` |
| 第 17 章（可插拔语音输出与编解码） | [`codes/chapters/ch03/audio/MANIFEST.json`](../codes/chapters/ch03/audio/MANIFEST.json) | 8 | `en_female_clean.wav` |
| 第 12 章 / 附录 B（多流排程与排障） | [`codes/chapters/ch04/audio/MANIFEST.json`](../codes/chapters/ch04/audio/MANIFEST.json) | 2 | `zh_female_clean.wav`、`zh_male_clean.wav` |
| 第 7、9 章（旗舰 ASR 与多说话人分离） | [`codes/chapters/ch05/audio/MANIFEST.json`](../codes/chapters/ch05/audio/MANIFEST.json) | 6 | `en_female_clean.wav`、`en_male_clean.wav`、`env_cafe_babble_real.wav` |
| 第 11、35 章（副语言与声学生成） | [`codes/chapters/ch06/audio/MANIFEST.json`](../codes/chapters/ch06/audio/MANIFEST.json) | 6 | `en_calm_slow.wav`、`en_expressive_fast.wav`、`en_female_clean.wav` |
| 第 10、11 章（通用音频理解与副语言） | [`codes/chapters/ch07/audio/MANIFEST.json`](../codes/chapters/ch07/audio/MANIFEST.json) | 6 | `en_calm_slow.wav`、`en_conversational_pause.wav`、`en_expressive_fast.wav`、`en_female_clean.wav`、`en_male_clean.wav`、`env_alarm_siren_real.wav`、`env_rain_real.wav`、`music_harmonic_real.wav` |
| 第 36 章（音乐、音效与开放指令分离） | [`codes/chapters/ch08/audio/MANIFEST.json`](../codes/chapters/ch08/audio/MANIFEST.json) | 6 | `music_harmonic_real.wav`、`music_percussion_real.wav` |
| 第 23 章（数据管线与预训练清洗） | [`codes/chapters/ch09/audio/MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json) | 4 | `en_expressive_fast.wav`、`env_cafe_babble_real.wav`、`music_harmonic_real.wav`、`zh_female_clean.wav` |
| 第 24～25 章（多模态 SFT 与在线 RL） | [`codes/chapters/ch10/audio/MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json) | 4 | `en_expressive_fast.wav`、`zh_female_clean.wav` |
| 第 18～19 章（全双工双声道回馈词/打断） | [`codes/chapters/ch11/audio/MANIFEST.json`](../codes/chapters/ch11/audio/MANIFEST.json) | 10 | `en_conversational_pause.wav`、`zh_female_clean.wav`、`zh_male_clean.wav`、`zh_speaker_c_clean.wav` |
| 第 18、21、22 章（丢包通道、Voice Agent 与服务） | [`codes/chapters/ch12/audio/MANIFEST.json`](../codes/chapters/ch12/audio/MANIFEST.json) | 6 | `zh_female_clean.wav`、`zh_male_clean.wav` |
| 第 22、31、35 章（异构量化、评测红线与声码器） | [`codes/chapters/ch13/audio/MANIFEST.json`](../codes/chapters/ch13/audio/MANIFEST.json) | 8 | `en_female_clean.wav`、`zh_female_clean.wav` |
| 第 37 章（空间阵列与双耳声场） | [`codes/chapters/ch15/audio/MANIFEST.json`](../codes/chapters/ch15/audio/MANIFEST.json) | 8 | `env_cafe_babble_real.wav`、`zh_female_clean.wav` |
| 第 35 章（离散扩散与现代声学生成） | [`codes/chapters/ch16/audio/MANIFEST.json`](../codes/chapters/ch16/audio/MANIFEST.json) | 6 | `en_male_clean.wav` |
| 第 27～28 章（安全护栏、鉴伪定位与水印） | [`codes/chapters/ch17/audio/MANIFEST.json`](../codes/chapters/ch17/audio/MANIFEST.json) | 8 | `en_female_clean.wav`、`en_male_clean.wav`、`en_speaker_b_clean.wav` |
| 第 37 章（具身音视频急停与机械声学） | [`codes/chapters/ch18/audio/MANIFEST.json`](../codes/chapters/ch18/audio/MANIFEST.json) | 4 | `ind_machine_fault_real.wav`、`ind_machine_healthy_real.wav`、`zh_male_clean.wav` |
| 第 31 章与延伸专题（四红线声调、脑机与生物工业声学） | [`codes/chapters/ch19/audio/MANIFEST.json`](../codes/chapters/ch19/audio/MANIFEST.json) | 10 | `bio_birdsong_real.wav`、`en_calm_slow.wav`、`ind_machine_fault_real.wav`、`ind_machine_healthy_real.wav`、`zh_four_tones.wav`、`zh_male_clean.wav` |

### 从导出样本做反例检查

| 问题 | 不播放也能检查的线索 | 失效边界 |
|---|---|---|
| 第 17 章（底层目录 `ch03`）分块接缝 | 硬切示例（`ch03_chunk_hard_click.wav`）在第 `5120` 帧（从 0 起算的 `0.32 s`）出现最大相邻差 `1.0958`，重叠相加示例（`ch03_chunk_ola_smooth.wav`）的最大相邻差为 `0.4508`（位于第 `4108` 帧）。两者均按满幅 `32768` 换算。 | 一次由负到正的跳变可超过 1。真实语音强瞬态也有较大相邻差分。 |
| 第 23 章（底层目录 `ch09`）停顿、削波与递归塌缩 | 对从起点无重叠切分的完整 20 ms 块，记录 RMS 不超过 `−50 dBFS` 的块数与触顶样本数（`rail_samples`）。当前真实母源版 `ch09_collapse_gen0_natural_prosody.wav` 与 `ch09_collapse_gen8_monotone.wav` 的静音块均为 `0/128` 块、触顶样本均为 `0`，改用幅值与高频直接对照（以下 dBFS 按 `32768` 满幅基准换算，与清单按 `32767` 记录相差约 `0.0003 dB`、三位小数舍入最多差 `0.001 dB`）：`gen0` 峰值 `0.8500`（`−1.412 dBFS`）、RMS `0.1552`（`−16.180 dBFS`）、`>4 kHz` 占比 `0.23%`，`gen8` 峰值降至 `0.5608`（`−5.024 dBFS`）、RMS `0.1490`（`−16.534 dBFS`）、`>4 kHz` 占比归零（`<0.0001%`）。同章清洗对照中，`ch09_wild_noisy_bgm_clipped.wav`（`3.20 s`）静音块 `0/160`、RMS `0.2864`（`−10.861 dBFS`）、峰值 `0.8490`（`−1.422 dBFS`，导出前削波后经共享增益缩放故 `rail_samples = 0`），清洗版 `ch09_emilia_cleaned_speech.wav`（`1.92 s`）静音块 `3/96`、RMS `0.1350`（`−17.391 dBFS`）、峰值 `0.8500`（`−1.412 dBFS`）。 | 停顿块数接近或同为 0 仍可能听感迥异。导出前削波后再整体衰减，最终 PCM 可完全不触及满幅。 |
| 第 18、21 章（底层目录 `ch12`）高频擦音 | 全段不加窗，按单边频谱能量计算高于 `4 kHz` 的比例，直流和奈奎斯特项只计一次。宽带示例（`ch12_clean_16k_wideband.wav`）实测为 `15.47%`，窄带蓝牙 HFP（`ch12_bluetooth_hfp_cvsd_8k.wav`）与 PSTN（`ch12_pstn_g711_mulaw_3k4.wav`）均为 `0.00%`（实测 `<0.000001%`）。 | 高频还包括噪声。无能量或奈奎斯特频率不超过 `4 kHz` 时返回空值。 |
| 第 31 章与延伸专题（底层目录 `ch19`；编解码声调保持另见第 17 章）四声 | 基于真实录音 `zh_four_tones.wav` 声道滤出的四个音节从 `0.08`、`0.72`、`1.36`、`2.00 s` 起，各在相对 `90`、`150`、`220`、`270`、`330`、`410 ms` 处取中心 `40 ms` 去均值波形。原片（`ch19_mandarin_4tones_clean.wav`）第一声稳于 `238.81 Hz`，第二声从 `181.82 Hz` 升至 `225.35 Hz`（约 `182 → 225 Hz`），第三声 `137.93 → 135.59 → 168.42 Hz`，第四声从 `213.33 Hz` 降至 `149.53 Hz`（约 `213 → 150 Hz`）；压平版（`ch19_mandarin_4tones_collapsed.wav`）四声均压平至 `192.77 Hz`（约 `193 Hz`）。 | 只在上述真实声道重合成元音中查找 `40～179` 样本延迟的自相关峰。最强峰至少达到零延迟值的一半，取达到最强峰 `90%` 的首个局部峰。整点延迟估算有误差，不能据此标注任意真人语音。 |

### 双语导览与参数化改参试听（不覆盖 112 段规范 WAV）

18 套音频生成器全部支持 `--guide --lang {zh,en}` 双语导览（`--lang en` 输出 0 残留中文字符）。其中 6 套生成器（底层兼容包名 → v3.0 现行正文：`ch00` 第 0/2 章、`ch03` 第 17 章、`ch05` 第 7/9 章、`ch12` 第 18/21 章、`ch13` 第 22 章、`ch15` 第 37 章）额外支持 `--custom-*` 改参试听：向 `/tmp/omni_custom_audio/<ch>`（须为独立目录，禁止指向仓库规范 `audio/` 目录）导出同组共享 `export_gain` 的基线/改参 A/B 对比 16 kHz PCM16 WAV、含 `sha256` 与 `bytes` 的 `MANIFEST.json`（不包含任何捏造的感知 `mos` 字段）以及零外链、禁用 `autoplay` 且附 `.vol-warn` 音量提示的离线 `index.html` 播放器。越界参数或覆盖规范目录的请求均以返回码 `2` 拒绝。

## 复核真人切片来源

2026-12-13 核查 [Internet Archive 的 Sestinas 条目](https://archive.org/details/sestinas_1808_librivox)及[文件元数据](https://archive.org/metadata/sestinas_1808_librivox)。条目标注 LibriVox、Public Domain Mark 1.0。这里记录来源标记，不另作授权判断。3 份 64 kbps 源 MP3 的字节数、SHA-1 均与当次元数据匹配。脚本固定这三份文件的 SHA-256。

可选复验需额外安装 FFmpeg。将下表链接的 3 个文件保持原名放在工作区外的同一目录，再执行以下命令。默认核验仅校对本地清单，`matched_recordings` 为 0 表示没有比对 MP3。

```sh
.venv/bin/python scripts/audit_audio_inventory.py --source-dir ../sestinas --json
```

逐个文件在解码输入前用 `-ss` 定位，读取 2.4 s 并转为 16 kHz 单声道小端 PCM16。每窗 38,400 帧。下表是 FFmpeg 9.0.2 在指定起点的零位移皮尔逊相关系数，未搜索其他位置。

| 源文件 | 起点 20 s | 起点 50 s | 起点 80 s |
|---|---:|---:|---:|
| [001](https://archive.org/download/sestinas_1808_librivox/sestinas_001_various_64kb.mp3) | 0.999969 | 0.999963 | 0.999968 |
| [002](https://archive.org/download/sestinas_1808_librivox/sestinas_002_various_64kb.mp3) | 0.999985 | 0.999987 | 0.999944 |
| [003](https://archive.org/download/sestinas_1808_librivox/sestinas_003_various_64kb.mp3) | 0.999941 | 0.999965 | 0.999875 |

低于 0.999 时先核对定位顺序和解码版本。以源片段为输入，按两段内积除以源片段平方和拟合电平倍数，9 个窗口约为 1.207～5.604 倍。高相关支持时间位置匹配，不代表样本逐点相同，也无法还原原始归一化算法。

## 离线配对练习

每个面板只评一种干预。可选 `plc`（正文第 18/21 章 / 底层目录 `ch12` 同一丢包模式下的补零与线性修复）、`rvq`（正文第 17 章 / 底层目录 `ch03` Q=1 与 Q=4）或 `tone`（正文第 31 章与延伸专题 / 底层目录 `ch19` 声调压平与原始轮廓）。括号内依次是基线与候选。脚本仅复制选定的基于真实母源加工的对照 WAV，原样保留共享增益，按匿名编号与播放顺序命名。不会播放、录音或联网。

1. 先用 `rehearsal` 演练。选择已有父目录下的新目录，避免把评分放进仓库。下例假设仓库上一级目录可写。

   ```sh
   .venv/bin/python scripts/listening_panel.py prepare ../demo-plc --mode rehearsal --contrast plc --listeners 4 --seed 61
   ```

2. `key.json` 由负责人单独保管。每人只取自己的匿名子目录，按 `1-1.wav`、`1-2.wav` 等依次试听三对。对每对都问“两个声音中你更愿意继续听哪一个？”。使用相同声路和音量。请用独立练习熟悉操作，避免提前展示原始文件名。看见密钥、题解或原始数据后就不再是有效盲听。
3. 在子目录的 `ratings.csv` 中只改最后两列。听完且可判时填 `rated` 和 −3 到 3 的整数，输入负数请用半角减号。−3 表示强烈偏好第一段，3 表示强烈偏好第二段，0 表示无偏好。跳过、听不清、设备故障分别填 `skipped`、`unclear`、`device_error`，分数留空。退出后清除全部评分和有关记录，三行统一记 `withdrawn`，分数留空。表单未填完、重排、错人、评分越界或刺激文件变动都会被拒绝。
4. 收齐后回填各自原目录，保留播放文件。分析演练数据可执行下列命令，输出仍标记为 `rehearsal`。

   ```sh
   .venv/bin/python scripts/listening_panel.py analyze ../demo-plc
   ```

5. 如有真实听众，先落实下表中的同意、退出和删除安排，再用 `--mode panel` 建立独立目录。分析该目录时须加 `--consent-confirmed`，仅表示负责人确认已取得同意并处理撤回，程序不能证明同意。不得把演练结果改作真人结果。

每人两次听到相同刺激对，顺序相反。首轮顺序在面板内尽量平衡。另随机插入一对第 2 章（`ch02`）原声和 STFT 重建，其 PCM 完全一致。该对的平分和非平分次数单列，不纳入效果估计，也不自动删人。

先把每次分数统一为候选相对基线的方向。只有两次都给出有效评分的听众进入均值，每人两次取平均后等权汇总。未完整评分者不补零，报告各状态数量和完整听众覆盖率。无完整听众时均值及区间为空，只有一人时保留均值，区间为空。其余情形以听众为单位有放回重抽 10,000 次，报告均值的 2.5% 和 97.5% 分位数。区间仅针对固定刺激对，少数听众可能得到很窄的离散区间，不宜推广到其他样本。

## 同面板可复用记录

以下表格留给新实验。**当前没有本次真人评分或偏好排名。** 调查开始前向听众说明目的、数据项、自愿退出与删除方式。只在取得知情同意后采集必要评分。用随机受试编号，退出联系表与成绩分开保管，指定删除责任人、撤回窗口、到期日及删除确认。默认不保留个人录音、姓名或设备标识。

| 项目 | 本次记录 |
|---|---|
| 研究问题、预注册比较与日期 | 未开展 |
| 设备、声路、采样率、音量校准、预热、时钟和网络 | 未验证 |
| 输入来源、分组、各文件哈希与导出增益 | 由核验结果选定 |
| 同意方式、撤回和删除安排 | 未采集 |
| 评委人数、刺激对数、有效评分数、退出或缺失原因 | 未采集 |
| 盲化方法、随机种子、AB/BA 顺序和解盲责任人 | 未实施 |
| 每对匿名评分、故障次数、声调与擦音等伪影描述 | 未采集 |
| 统计单位、配对差、95% 置信区间 | 未估计 |
| 等效文字提示、键盘与屏幕阅读器验证 | 未验证 |

## English

[简体中文](#top) · [Course Home](../chapters_en/00_overview.md)

Run `.venv/bin/python scripts/audit_audio_inventory.py` (or `--json`), `.venv/bin/python scripts/build_audio_pack_v2.py --check`, `.venv/bin/python scripts/audit_audio_v2.py`, and `.venv/bin/python scripts/audit_audio_real_bench.py` from the repository root with no sound card or network required. Lower device volume before playback; without audio hardware, verify every contrast from the waveform measurements and time windows above.

The repository ships **162 bundled 16 kHz, 16-bit PCM WAV files** plus **120 real-world benchmark Ogg/Opus clips** across five layers:

- **18 real audio masters** (`assets/audio/real_voice/downloaded/`, `2.22 MiB`, SHA-256 locked in `THIRD_PARTY.md` §1.2) and **9 standalone LibriVox excerpts** (`assets/audio/real_voice/MANIFEST.json`, Public Domain Mark 1.0, `0.66 MiB`).
- **112 shared-gain audition WAVs** across 18 chapter suites (108 deterministically processed from real masters + 4 pure physical sweep/breath mechanism demos; 36 shared-gain groups; verify pre-export scaling via `--check` and `--guide`).
- **23 Audio Pack v2 WAVs** in [`assets/audio/v2/MANIFEST_V2.json`](../assets/audio/v2/MANIFEST_V2.json) (37 indexed clips total: 14 reused real masters, 4 `real_derived_dsp` clips, and 19 MIT-licensed `controlled_tts_demo` tracks serving micro-toys, workshops, and **9 audio-enabled browser tools** out of 14 active tools, 8 with Audio Pack v2).
- **120 real-benchmark Opus clips** in [`assets/audio/real_bench/MANIFEST_REAL.json`](../assets/audio/real_bench/MANIFEST_REAL.json) + `audio_peaks_opus.json` (`2.22 MiB`, **20 shared-gain groups** at `-18.0 dBFS` target RMS and `<= 1e-6` per-group gain spread, isolated from `MANIFEST_V2.json` and audited by Guard `N-05` `scripts/audit_audio_real_bench.py` for 120/120 zero-orphan coverage and license hygiene).

Across all layers, each static site renders **416** `<audio>` players with `autoplay` disabled. `audit_audio_inventory.py` audits the 121 chapter-manifest + LibriVox files, `audit_audio_v2.py` verifies Audio Pack v2, `audit_audio_real_bench.py` verifies all 120 Opus clips, and the 16 planned anchors in [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) are listed separately.

Without listening, the audit verifies four offline PCM cues against current on-disk WAVs (showing v3.0 textbook chapters alongside legacy packages):

- **Ch 17 (`ch03`) splice jump**: `1.0958` hard cut at frame `5120` (`0.32 s`) vs. `0.4508` OLA at frame `4108`.
- **Ch 23 (`ch09`) pause/clipping/collapse**: `0/128` quiet 20 ms blocks and `0` rail samples on both `gen0` and `gen8`, with peak/RMS/`>4 kHz` dropping from `0.8500` / `0.1552` / `0.23%` on `gen0` to `0.5608` / `0.1490` / `0.00%` on `gen8`; wild-vs-cleaned moves from `0/160` quiet blocks and `0.2864` RMS to `3/96` and `0.1350` RMS (`rail_samples = 0` after shared-gain export scaling).
- **Ch 18 & 21 (`ch12`) `>4 kHz` fricative share**: `15.47%` wideband vs. `0.00%` HFP/PSTN (`<0.000001%`).
- **Ch 31 & Web Extension (`ch19`) Mandarin tones**: resynthesized from `zh_four_tones.wav` (centered 40 ms autocorrelation: Tone 1 `238.81 Hz`, Tone 2 `181.82–225.35 Hz`, Tone 3 `137.93–135.59–168.42 Hz`, Tone 4 `213.33–149.53 Hz`, vs. flattened `192.77 Hz`).

Real-voice provenance was verified on `2026-12-13` against Internet Archive `sestinas_1808_librivox` (3 source MP3s with locked SHA-256). With FFmpeg installed, `--source-dir ../sestinas --json` checks all nine 2.4 s windows (at 20, 50, and 80 s), giving zero-lag Pearson correlations between `0.999875` and `0.999987`.

For offline paired listening, `scripts/listening_panel.py` prepares anonymized AB/BA panels for `plc` (Ch 18/21, `ch12`), `rvq` (Ch 17, `ch03`), or `tone` (Ch 31 & extension, `ch19`) while preserving shared export gains and inserting one identical-PCM Ch 2 (`ch02`) sanity pair. Rehearse with `--mode rehearsal` outside the repository and keep `key.json` separate from listener folders.

Real-listener sessions require `--mode panel`, documented informed consent, withdrawal and deletion procedures, and `--consent-confirmed` during analysis (10,000-resample listener-level bootstrap 95% CI). **No live human listening scores or preference rankings are recorded here yet**; never relabel rehearsal data as human results.

All 18 audio suites support bilingual `--guide --lang {zh,en}` walkthroughs (`--lang en` emits 0 CJK characters). Six suites (`ch00` Ch 0/2, `ch03` Ch 17, `ch05` Ch 7/9, `ch12` Ch 18/21, `ch13` Ch 22, `ch15` Ch 37) also expose `--custom-*` flags for parameterized A/B comparison.

Custom runs export shared-gain 16 kHz PCM16 WAVs, a verified `MANIFEST.json` (`sha256` and `bytes`, zero fabricated `mos` keys), and an offline zero-CDN `index.html` player (no `autoplay`, visible `.vol-warn` notice) to `/tmp/omni_custom_audio/<ch>`. Out-of-range parameters or targeting canonical `audio/` directories exit with code `2`.
