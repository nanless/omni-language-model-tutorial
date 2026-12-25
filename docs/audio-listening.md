# 试听资产核对与配对盲听记录

[English](#english)

## 先核对信号

在仓库根目录运行以下命令。无须声卡或网络，脚本只读文件。试听前请调低设备音量。没有音频设备时，可按每段的文字说明、时间窗和信号测量复算。

```sh
.venv/bin/python scripts/audit_audio_inventory.py
.venv/bin/python scripts/audit_audio_inventory.py --json
```

- 18 份章节清单共 112 段合成音频、36 组共享增益。每组的 `export_gain` 表示整组导出的固定倍数。章内有多组，组间不保证电平可比。逐文件复查声明及解码后的电平。要验证增益确实施加到合成前的波形，还要运行对应生成器的 `--check`，再用 `--guide` 查看同源对照。
- [录音清单](../assets/audio/real_voice/MANIFEST.json)另列 9 段 LibriVox 真人朗读。单段独立截取并调过电平。请按录音与原件的关系核对来源，不用不同切片的响度推断模型优劣。
- [手册 05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md) 的 16 段准入计划单列，不计入这 121 段现有文件。

这 121 段文件均为 16 kHz、16 位 PCM。正文第 9 章（底层兼容目录 `ch11`）的两个声道依次为用户和系统，正文第 18 章（底层兼容目录 `ch15`）依次为左耳和右耳。校验包括整文件 SHA-256、帧数、时长、采样格式、分声道峰值与均方根。电平按 32768 为满幅换算。第 0 章（`ch00`）的清单保留两位小数，允许 0.006 dB 的舍入及量化误差，其余章允许 0.002 dB。PCM 摘要另列，可发现文件头不同但样本一致的情形。

### 从导出样本做反例检查

| 问题 | 不播放也能检查的线索 | 失效边界 |
|---|---|---|
| 第 3 章（`ch03`）分块接缝 | 硬切示例在第 7680 帧（从 0 起算的 0.48 s）出现最大相邻差约 1.058，重叠相加示例的最大差约 0.123。两者均按满幅换算。 | 一次由负到正的跳变可超过 1。强瞬态也有大差分。 |
| 第 11 章（底层目录 `ch09`）停顿与削波 | 对从起点无重叠切分的完整 20 ms 块，记录 RMS 不超过 −50 dBFS 的块数。自然韵律片段有 22/128 块，单调片段有 23/128 块。另计触及 PCM 上下限的样本。 | 停顿块数接近也可能听起来很不同。导出前削波后再整体衰减，最终 PCM 可完全不触及满幅。 |
| 第 10 章（底层目录 `ch12`）高频擦音 | 全段不加窗，按单边频谱能量计算高于 4 kHz 的比例，直流和奈奎斯特项只计一次。宽带示例约 18.39%，窄带 HFP 与 PSTN 示例均低于 0.001%。 | 高频还包括噪声。无能量或奈奎斯特频率不超过 4 kHz 时返回空值。 |
| 第 20 章（底层目录 `ch19`；声调原理见第 3 章 §3.3.4）四声 | 四个音节从 0.08、0.72、1.36、2.00 s 起，各取相对 90、150、220、270、330、410 ms 处的 40 ms 去均值波形。原片第二声约从 182 Hz 升至 225 Hz，第四声约从 213 Hz 降至 148 Hz。压平版均约 193 Hz。 | 只在上述合成元音中查找 40～179 样本延迟的自相关峰。最强峰至少达到零延迟值的一半，取达到最强峰 90% 的首峰。整点延迟估算有误差，不能据此标注任意真人语音。 |

### 双语导览与参数化改参试听（不覆盖 112 段规范 WAV）

18 套音频生成器全部支持 `--guide --lang {zh,en}` 双语导览（`--lang en` 输出 0 残留中文字符）。其中 6 套生成器（底层兼容包名 → 对应现行正文：`ch00` 第 0 章、`ch03` 第 3 章、`ch05` 第 4 章、`ch12` 第 10 章、`ch13` 第 14 章、`ch15` 第 18 章）额外支持 `--custom-*` 改参试听：向 `/tmp/omni_custom_audio/<ch>`（须为独立目录，禁止指向仓库规范 `audio/` 目录）导出同组共享 `export_gain` 的基线/改参 A/B 对比 16 kHz PCM16 WAV、含 `sha256` 与 `bytes` 的 `MANIFEST.json`（不包含任何捏造的感知 `mos` 字段）以及零外链、禁用 `autoplay` 且附 `.vol-warn` 音量提示的离线 `index.html` 播放器。越界参数或覆盖规范目录的请求均以返回码 `2` 拒绝。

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

每个面板只评一种干预。可选 `plc`（正文第 10 章 / 底层目录 `ch12` 同一丢包模式下的补零与线性修复）、`rvq`（第 3 章 `ch03` Q=1 与 Q=4）或 `tone`（正文第 20 章 / 底层目录 `ch19` 声调压平与原始轮廓，声调原理亦见第 3 章 §3.3.4）。括号内依次是基线与候选。脚本仅复制选定的合成 WAV，原样保留共享增益，按匿名编号与播放顺序命名。不会播放、录音或联网。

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

每人两次听到相同刺激对，顺序相反。首轮顺序在面板内尽量平衡。另随机插入一对第 2 章原声和 STFT 重建，其 PCM 完全一致。该对的平分和非平分次数单列，不纳入效果估计，也不自动删人。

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

Run `.venv/bin/python scripts/audit_audio_inventory.py` (or `--json`) from the repository root with no sound card or network required. Lower device volume before playback; without audio hardware, verify every contrast from the waveform measurements and time windows above.

The repository ships **121 files** (16 kHz, 16-bit PCM): 112 synthetic WAVs across 18 chapter manifests (36 shared-gain groups; check pre-export scaling via `--check` and `--guide`) plus 9 individually leveled LibriVox clips (`assets/audio/real_voice/MANIFEST.json`, Public Domain Mark 1.0). The 16 planned anchors in [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) are listed separately.

Without listening, the audit checks four PCM cues (showing current textbook chapter numbers alongside legacy physical code packages): Ch 3 (`ch03`) splice jump (`1.058` hard cut vs `0.123` OLA at frame 7680), Ch 11 (`ch09`) low-RMS blocks (`22/128` vs `23/128`) and clipping, Ch 10 (`ch12`) `>4 kHz` fricative share (`18.39%` wideband vs `<0.001%` HFP/PSTN), and Ch 20 (`ch19`, linked to Ch 3 §3.3.4) tones (Tone 2 `182–225 Hz`, Tone 4 `213–148 Hz`, flat `~193 Hz`).

Real-voice provenance was verified on `2026-12-13` against Internet Archive `sestinas_1808_librivox` (3 source MP3s with locked SHA-256). With FFmpeg installed, `--source-dir ../sestinas --json` checks all nine 2.4 s windows (at 20, 50, and 80 s), giving zero-lag Pearson correlations between `0.999875` and `0.999987`.

For offline paired listening, `scripts/listening_panel.py` prepares anonymized AB/BA panels for `plc`, `rvq`, or `tone` while preserving shared export gains and inserting one identical-PCM Ch 2 sanity pair. Rehearse with `--mode rehearsal` outside the repository and keep `key.json` separate from listener folders.

Real-listener sessions require `--mode panel`, documented informed consent, withdrawal and deletion procedures, and `--consent-confirmed` during analysis (10,000-resample listener-level bootstrap 95% CI). **No live human listening scores or preference rankings are recorded here yet**; never relabel rehearsal data as human results.

All 18 audio suites support bilingual `--guide --lang {zh,en}` walkthroughs (`--lang en` emits 0 CJK characters). Six suites (legacy code packages → current chapters: `ch00` Ch 0, `ch03` Ch 3, `ch05` Ch 4, `ch12` Ch 10, `ch13` Ch 14, `ch15` Ch 18) also expose `--custom-*` flags to export shared-gain baseline/tweaked A/B 16 kHz PCM16 WAVs, a verified `MANIFEST.json` (`sha256` and `bytes`, zero fabricated `mos` keys), and an offline zero-CDN `index.html` player (no `autoplay`, visible `.vol-warn` notice) to `/tmp/omni_custom_audio/<ch>`. Out-of-range parameters or targeting canonical `audio/` directories exit with code `2`.
