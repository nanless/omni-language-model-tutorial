# 第三方组件、公开数据与四层许可边界声明（THIRD_PARTY.md）

[English](#english)

本仓库采用双许可发布原创资产，并严格隔离随仓第三方组件与按需稀疏检出的上游开源项目：

- **原创代码、纯 NumPy 教学内核、构建脚本与测试套件**：采用 **MIT License**（见根目录 [`LICENSE`](LICENSE)）。
- **原创双语教材正文、研究手册与教学插图**：采用 **CC BY-NC-SA 4.0**（见根目录 [`LICENSE-DOCS`](LICENSE-DOCS)）。
- **上游清单与检出规范唯一事实来源（SSOT）**：完整双语第三方详表以 [`codes/chapters/ch00/THIRD_PARTY.md`](codes/chapters/ch00/THIRD_PARTY.md) 与 [`codes/chapters/ch00/THIRD_PARTY_EN.md`](codes/chapters/ch00/THIRD_PARTY_EN.md) 为准，按需稀疏检出与五级许可门禁规范以 [`codes/chapters/ch00/upstream/README.md`](codes/chapters/ch00/upstream/README.md) 与 [`codes/chapters/ch00/upstream/README_EN.md`](codes/chapters/ch00/upstream/README_EN.md) 为准。

## 1. 随仓打包的第三方运行时资产（保留原始许可证）

所有随仓分发的第三方静态资源均完整保留原始许可证与版权声明，绝不重新许可：

| 资产路径 | 上游项目与版本 | 原始许可证 | 用途与校验方式 |
|---|---|---|---|
| `scripts/vendor/mathjax-3.2.2/` | MathJax 3.2.2（SVG + WOFF 字体） | **Apache-2.0** | 离线站点与 PDF 数学公式排版；`scripts/build_pdf.py` 对 9 个活跃 SVG/SRE/度量与 TOC 无衬线字体文件逐字节校验 SHA-256，对原始 `LICENSE` 与其余 20 个旧版 WOFF 字体做存在性与非空校验 |
| `scripts/vendor/mathjax-3.2.2/a11y/sre.js`、`sre/mathmaps/` | Speech Rule Engine (SRE) 4.0.6 | **Apache-2.0** | PDF/UA-1 公式无障碍英文朗读语义树；保留原始 `SRE-LICENSE` |

## 1.1 随仓打包的公有领域真人语音切片（`assets/audio/real_voice/`）

本仓库附带 **9 条 2.4 秒的真人语音切片**（16 kHz 单声道，合计 693,690 字节，约 **0.66 MiB**），来源为 **LibriVox** 公有领域录音 `sestinas_1808_librivox`（Sestinas 诗集朗读），许可为 **[Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/)**。

- 每条的原始文件、偏移秒数、SHA-256 与字节数见 [`assets/audio/real_voice/MANIFEST.json`](assets/audio/real_voice/MANIFEST.json)。
- 用途：为第 3/4/5/9/16 章提供**真实人声对照锚点**（作为未经本仓 DSP 加工的公有领域原声对照锚点，与基于 `downloaded/` 加工的章节对照 WAV 互相印证）。
- 处理：仅做截取、响度归一化（`loudnorm I=-20`）并施加 15 ms 尾部半余弦淡出消除切尾爆音，未做任何内容修改；原始录音本身无版权限制，署名非强制但在此保留出处。

## 1.2 随仓打包的真实母源音频库（`assets/audio/real_voice/downloaded/`，18 段 WAV）

目录 `assets/audio/real_voice/downloaded/` 随仓收录 **18 段 16 kHz 单声道 16-bit PCM 真实母源 WAV**（合计 **2,324,312 字节**，约 **2.22 MiB**），供全书 18 套章节音频生成器（112 段对照 WAV）作为确定性信号变换基底，均完整保留原始许可与署名，不重新许可：

- **10 段中英文真实人声母源**（合计 1,299,960 字节，约 1.24 MiB；裁剪偏移、响度与频谱诊断见 [`speech_sources.json`](assets/audio/real_voice/downloaded/speech_sources.json)）：包含 9 段 LibriVox 公有领域朗读（[Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/)）与 1 段 Wikimedia Commons 普通话四声调朗读（[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)）。
- **8 段真实非人声母源**（每段 4.00 秒、128,044 字节，合计 1,024,352 字节，约 0.98 MiB；完整元数据见 [`scene_sources.json`](assets/audio/real_voice/downloaded/scene_sources.json)）：涵盖 ESC-50 / Freesound 环境声（[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)）、Wikimedia Commons 餐厅环境声 / 巴赫钢琴 / 非洲鼓 / 野生夜莺鸟鸣（Public Domain / [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)），以及凯斯西储大学（CWRU）轴承数据中心公开学术实测振动数据。

> **本仓技术处理说明**：下表 18 段母源均已由本仓统一做**裁剪、16 kHz 单声道 PCM16 重采样、RMS 归一化与 15 ms 淡入淡出**（其中 `zh_four_tones.wav` 系依 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 声明上述技术改编，未更改原始语音内容）。

| 文件名（时长） | 语种 / 来源与署名 | 原始许可协议 | 原始出处 | SHA-256（磁盘实测） |
| :--- | :--- | :--- | :--- | :--- |
| `zh_female_clean.wav`（3.76 s） | 中文清晰女声；LibriVox `panghuang_1910_librivox`（鲁迅《徬徨·祝福》，Tina Ding 朗读，34.78 s 起） | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | [archive.org 源文件](https://archive.org/download/panghuang_1910_librivox/panghuang_01_lu_128kb.mp3) | `6f72a391456192ef42e55e3cbdcc867d7a833508b0fe7a76fe9e6a3236508423` |
| `zh_male_clean.wav`（3.96 s） | 中文清晰男声；LibriVox `cowherd_and_weaver_girl_2007_librivox`（《牛郎織女傳》Ch.01，Guomin Do 朗读，79.42 s 起） | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | [archive.org 源文件](https://archive.org/download/cowherd_and_weaver_girl_2007_librivox/cowherdweavergirl_01_zhu_128kb.mp3) | `0a9b16cd11b01336869a161ee729bad65b6f73352b1a9f3144a9df6cfb438186` |
| `zh_four_tones.wav`（4.44 s） | 普通话四声调（mā má mǎ mà）；Wikimedia Commons `File:Zh-pinyin_tones_with_ma.ogg`（Peter Isotalo / User:Karmosin，0.00 s 起；本仓作裁剪、16 kHz PCM16 重采样、RMS 归一化与 15 ms 淡入淡出） | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | [Wikimedia 源文件](https://upload.wikimedia.org/wikipedia/commons/6/64/Zh-pinyin_tones_with_ma.ogg) | `e2dd43c50056c636e45b17069c2a533f7170846f9efe2bebc7208e8d1e46a604` |
| `en_female_clean.wav`（3.83 s） | 英文清晰女声；LibriVox `spc203_2005_librivox`（Lewis Way *Borodino*，Sonia 朗读，77.49 s 起） | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | [archive.org 源文件](https://archive.org/download/spc203_2005_librivox/spc203_borodino_ss_128kb.mp3) | `972915420437b39e0614a938f62d7ba108aa08daee73eccda3baa413c57d718f` |
| `en_male_clean.wav`（4.19 s） | 英文清晰男声；LibriVox `adventuressherlockholmes_v4_1501_librivox`（柯南·道尔《福尔摩斯探案集》Ch.01，David Clarke 朗读，39.72 s 起） | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | [archive.org 源文件](https://archive.org/download/adventuressherlockholmes_v4_1501_librivox/adventuresofsherlockholmes_01_doyle_128kb.mp3) | `d8391a25dc18dfd5c837eeec698fb4bd245a74048514cf6556430633084976b7` |
| `en_expressive_fast.wav`（4.12 s） | 英文富表现力快语速；LibriVox `adventures_of_tom_sawyer_1402_librivox`（马克·吐温《汤姆·索亚历险记》戏剧版 Ch.01，Full Cast，79.06 s 起） | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | [archive.org 源文件](https://archive.org/download/adventures_of_tom_sawyer_1402_librivox/adventuresoftomsawyer_01_twain_128kb.mp3) | `193429a316ee4d0e6c35602a2b8de6382aadde473925b3e7798374d8f17aa286` |
| `en_calm_slow.wav`（4.58 s） | 英文舒缓慢速朗读；LibriVox `spc203_2005_librivox`（Ambrose Bierce *Contemplation*，Dale Grothmann 朗读，38.36 s 起） | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | [archive.org 源文件](https://archive.org/download/spc203_2005_librivox/spc203_contemplation_dg_128kb.mp3) | `009ed77caf33582feb3c1b8fd48f30d817397b884ddeb380d17c9ca3cce71bcd` |
| `en_speaker_b_clean.wav`（3.63 s） | 英文第三说话人；LibriVox `spc203_2005_librivox`（Nannie Rebecca Glass *Answered*，Bruce Kachuk 朗读，40.79 s 起） | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | [archive.org 源文件](https://archive.org/download/spc203_2005_librivox/spc203_answered_bk_128kb.mp3) | `3dbf35dcfafbd63259de976c589b53f43f1ca6268c96361b2440341d8c9975ab` |
| `zh_speaker_c_clean.wav`（3.46 s） | 中文第三说话人；LibriVox `truestoryahq_1612_librivox`（鲁迅《阿Q正传》Ch.01，Vivienne Wong 朗读，48.60 s 起） | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | [archive.org 源文件](https://archive.org/download/truestoryahq_1612_librivox/trueQ_01_lu_128kb.mp3) | `ae1354cb0837979d4d0ed7617d6a649ca2102451e4f6da4be14c8f35e0e08b30` |
| `en_conversational_pause.wav`（4.64 s） | 英文口语停顿演讲；LibriVox `twainsspeechesv2_1704_librivox`（*Mark Twain's Speeches, Part 2* 002，John Greenman 朗读，73.32 s 起） | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | [archive.org 源文件](https://archive.org/download/twainsspeechesv2_1704_librivox/twainsspeechesv2_002_twain_128kb.mp3) | `9360b5674704cdc11c0f9e0342fbcd5c91933c5dadecaca21f5a4297678cc33b` |
| `env_rain_real.wav`（4.00 s） | 自然雨声；ESC-50 `1-21189-A-10.wav`（源自 Freesound `#21189` *Louisiana Rain 1.wav*，uberhuberman 录制；ESC-50 策展：Karol J. Piczak (2015)，0.50 s 起） | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)（ESC-10 子集另注 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)） | [ESC-50 源文件](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-21189-A-10.wav) / [Freesound #21189](https://freesound.org/people/uberhuberman/sounds/21189/) | `9ce405819279680b46b5495a3c801e5e3b0d4ce450f2426c2cfa5731d8b5dd68` |
| `env_alarm_siren_real.wav`（4.00 s） | 警笛扫频环境声；ESC-50 `2-70936-A-42.wav`（源自 Freesound `#70936` *police.wav*，guitarguy1985 录制；ESC-50 策展：Karol J. Piczak (2015)，0.50 s 起） | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [ESC-50 源文件](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/2-70936-A-42.wav) / [Freesound #70936](https://freesound.org/people/guitarguy1985/sounds/70936/) | `21f5a911a0b5ce4f017503357377a884fed07e3b0d4525212799bbe35ab60e16` |
| `env_cafe_babble_real.wav`（4.00 s） | 餐厅/咖啡馆人群底噪；Wikimedia Commons `File:Restaurant_ambience.ogg`（stephan 录制，36.00 s 起） | Public Domain | [Wikimedia 源文件](https://upload.wikimedia.org/wikipedia/commons/b/b5/Restaurant_ambience.ogg) | `030b5b8a81dcfd30d00141a47856114fb2217fee6fe12aaf4ba530420554f3cb` |
| `music_harmonic_real.wav`（4.00 s） | 钢琴和声乐段；Wikimedia Commons 巴赫《平均律》第 1 册 BWV 846 前奏曲（Kimiko Ishizaka 演奏，84.00 s 起） | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Wikimedia 源文件](https://upload.wikimedia.org/wikipedia/commons/b/b6/Kimiko_Ishizaka_-_Bach_-_Well-Tempered_Clavier%2C_Book_1_-_01_Prelude_No._1_in_C_major%2C_BWV_846.ogg) | `cdec11ef7d63286b3114e3c10df1f9acd180b95dc262735f684a3a6c4d3f8a16` |
| `music_percussion_real.wav`（4.00 s） | 陶瓷非洲鼓节奏；Wikimedia Commons `File:Ceramic_Djembe.wav`（RutgerMuller 录制，0.50 s 起） | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Wikimedia 源文件](https://upload.wikimedia.org/wikipedia/commons/d/de/Ceramic_Djembe.wav) | `665a3ba3ec301353664f6d522b9afc2b7ee19de46c5d82276aadb6e8d5c93ed9` |
| `bio_birdsong_real.wav`（4.00 s） | 野生夜莺鸟鸣（4–8 kHz 高频）；Wikimedia Commons `File:Common_Nightingale's_song_2.ogg`（Digweed1 录制，26.00 s 起） | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Wikimedia 源文件](https://upload.wikimedia.org/wikipedia/commons/9/91/Common_Nightingale%27s_song_2.ogg) | `ea58dff0eb986c212fa02c50ea6b1392fd94598a0533f43e4888936548765dbe` |
| `ind_machine_healthy_real.wav`（4.00 s） | 健康轴承振动信号；CWRU Bearing Data Center `Normal_0`（`97.mat` / `X097_DE_time`，48 kHz 驱动端 0 HP，3:1 抗混叠降采 16 kHz，0.50 s 起） | CWRU 学术公开研究数据 | [CWRU 数据页](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) / [97.mat](https://engineering.case.edu/sites/default/files/97.mat) | `c0ea32957c0b1ed91147ef08288a455d0f7470349aacff3da0fdb7b3b35c67a7` |
| `ind_machine_fault_real.wav`（4.00 s） | 外圈故障轴承振动信号；CWRU Bearing Data Center `OR007@6_0`（`135.mat` / `X135_DE_time`，0.007 in 外圈 6 点钟故障 0 HP，3:1 降采 16 kHz，0.50 s 起） | CWRU 学术公开研究数据 | [CWRU 数据页](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) / [135.mat](https://engineering.case.edu/sites/default/files/135.mat) | `867e7bc6a742f7d56ac7af9bd764578d0b3002605b36dca13982d88f65f5e0c5` |

## 1.3 Audio Pack v2 教学音频包（`assets/audio/v2/`，23 段专有教学 WAV / 清单索引 37 段）

目录 [`assets/audio/v2/`](assets/audio/v2/README.md) 随仓交付第二代教学音频包（`omni_audio_pack_v2`，清单见 [`MANIFEST_V2.json`](assets/audio/v2/MANIFEST_V2.json)），与 `assets/audio/real_voice/` 及各章对照音频共同构成全仓 **162 段随仓 WAV**（18 段真实母源 + 9 段 LibriVox 切片 + 112 段章节对照 + 23 段 Audio Pack v2 专有教学 WAV）：

- **`real_public_archive`（14 段）**：只读复用 `assets/audio/real_voice/downloaded/` 中的既有公开真实母源，不修改原文件并保留原始许可。
- **`real_derived_dsp`（4 段）**：基于上述公开母源做确定性裁剪、节拍重排与共享增益淡入淡出（咖啡馆 3.20 s 底噪、120 BPM 真实陶鼓环、0 ms / +120 ms 音画同步对照），继承 Public Domain / [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) 原始许可。
- **`controlled_tts_demo`（19 段）**：由 [`scripts/build_audio_pack_v2.py`](scripts/build_audio_pack_v2.py) 经本机离线语音合成器与确定性声学处理生成的现代教学对照音轨（Hero Clip 干声与混音、同句反讽/四情、双声道全双工、密集擦音与急停指令），按 **MIT License** 随仓发布并在元数据中如实标明来源层级，绝不冒充真人录音；由 `scripts/build_audio_pack_v2.py --check` 与 `scripts/audit_audio_v2.py` 执行哈希与声学门禁校验。

## 1.4 规划中的 16 段真实短音频锚点规范

随第 15 章（`§15.1.2`）与 `HB-05` 规范定义的 **16 段规划中真实短音频锚点**仅限选取 **CC0 或 CC-BY-4.0** 公开语料的 2～4 秒摘录；后续引入仓库时必须同步登记原始文件 URL、SHA-256、裁剪起止秒数与完整署名，且绝不重新许可。

## 2. 上游开源参考仓库锁表（`SOURCES.lock.json`，不随仓打包源码或权重）

[`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json)（`schema_version: 2.1`）跨九大技术分类（Cat 1–Cat 9）登记并锁定 **278 个**上游开源项目（267 个 GitHub + 11 个 Hugging Face，覆盖 `C1-33` DualCodec、`C2-50` Voxtral-Mini-4B-Realtime、`C4-17/18` DAPO/Dr. GRPO、`C7-32`–`C7-35` AudioSAE/JALMBench/tau2-bench/SACRED-Bench、`C8-18` SARSteer、`C9-18` GTCRN 以及第 17 章离散扩散仓库 `C2-44`–`C2-47`）：

- **100% 提交锚定与零随仓分发**：全部 278 个条目均锁定实测 40 位 Git 提交 SHA（0 仓 `unverified_upstream`），本仓库不随 Git 树打包任何第三方上游源码、预训练权重或训练语料。
- **四层合规审计与五级门禁**：按“代码许可 × 权重许可 × 训练语料遗传条款 × 内嵌第三方依赖”四层记录，由 [`codes/chapters/ch00/upstream/fetch_upstreams.py`](codes/chapters/ch00/upstream/fetch_upstreams.py) 执行五级门禁。默认仅允许稀疏拉取 `permissive`（206 仓）与 `weak_copyleft`（4 仓），合计 210 仓；默认拒绝 `strong_copyleft` 2 仓与 `non_commercial_research` 66 仓，合计 68 仓显式授权。其中 `strong_copyleft` 独立隔离 `C9-08 Plachtaa/seed-vc`（GPL-3.0）与 `C4-07 unslothai/unsloth`（AGPL-3.0 Studio/CLI），须显式传 `--allow-copyleft`，非商研究仓（含无根目录 LICENSE 的 `C4-17 BytedTsinghua-SIA/DAPO` 等 `L14` 条目）须显式传 `--allow-non-commercial`；检出时自动注入 `GIT_LFS_SKIP_SMUDGE=1` 与 42 条二进制排除规则。
- **商业化前置核查**：商业部署前请对照 [`codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md`](codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与第 15 章中 `L01`–`L29`（29 条）条款逐层核验上游仓库根目录 `LICENSE`、模型卡权重协议与训练数据遗传限制。

## English

This repository publishes original assets under a dual license while isolating bundled third-party runtimes, public-domain voice clips, and opt-in upstream references.

- **Dual-License Split**: Original software, pure-NumPy kernels, build scripts, and tests use the **MIT License** ([`LICENSE`](LICENSE)). Original bilingual chapters, research handbooks, and instructional figures use **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS)).
- **Vendored MathJax 3.2.2 & SRE 4.0.6**: Offline equation rendering assets under `scripts/vendor/mathjax-3.2.2/` retain **Apache-2.0** (`LICENSE` and `SRE-LICENSE`), with SHA-256 verification on 9 active SVG, SRE, metric-font, and SansSerif TOC font files (and presence/non-empty checks on `LICENSE` plus the 20 remaining legacy WOFF fonts).
- **Bundled Real Voice & Master Audio Clips**: Nine 2.4-second LibriVox excerpts in [`assets/audio/real_voice/`](assets/audio/real_voice/MANIFEST.json) (`0.66 MiB`, **[Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/)**, trimmed, loudness-normalized via `loudnorm I=-20`, with a 15 ms half-cosine tail fade-out to prevent end-of-clip clicks) plus 18 real 16 kHz mono PCM16 master WAVs in `assets/audio/real_voice/downloaded/` (`2.22 MiB` total, trimmed, resampled to 16 kHz mono PCM16, RMS-normalized, with 15 ms fade-in/out: 10 Mandarin/English speech clips in [`speech_sources.json`](assets/audio/real_voice/downloaded/speech_sources.json) under [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) / [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) and 8 environmental, music, birdsong, and CWRU bearing vibration clips in [`scene_sources.json`](assets/audio/real_voice/downloaded/scene_sources.json) under Public Domain / [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) / CWRU public academic dataset terms, all SHA-256 verified—see the 18-row full license and SHA-256 provenance table in Section 1.2 above). Specifically, `zh_four_tones.wav` adapts Wikimedia Commons `File:Zh-pinyin_tones_with_ma.ogg` by **Peter Isotalo (`User:Karmosin`)** under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) with technical trimming, 16 kHz mono PCM16 resampling, RMS normalization, and 15 ms fade-in/out (no spoken content modified). Sixteen additional planned short real-speech anchors require CC0 or CC-BY-4.0 provenance.
- **Audio Pack v2 (`assets/audio/v2/`, 23 dedicated teaching WAVs / 37 indexed clips; 162 bundled WAVs total)**: [`assets/audio/v2/MANIFEST_V2.json`](assets/audio/v2/MANIFEST_V2.json) indexes 37 clips across three explicit provenance tiers—14 `real_public_archive` reused masters (unmodified), 4 `real_derived_dsp` deterministic trims/re-arrangements retaining Public Domain / CC0 1.0 terms, and 19 `controlled_tts_demo` offline deterministic teaching tracks released under the MIT License and explicitly labeled as controlled TTS demos (never misrepresented as human recordings), verified by `scripts/build_audio_pack_v2.py --check` and `scripts/audit_audio_v2.py`.
- **278 Pinned Upstreams (5 License Tiers)**: [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) pins 278 repositories (267 GitHub + 11 Hugging Face) across 9 categories without bundling upstream code or weights in Git. [`fetch_upstreams.py`](codes/chapters/ch00/upstream/fetch_upstreams.py) permits 210 default repositories (206 `permissive`, 4 `weak_copyleft`) and gates 68 opt-in entries (2 `strong_copyleft` via `--allow-copyleft`, 66 `non_commercial_research` via `--allow-non-commercial`, including `C4-17 BytedTsinghua-SIA/DAPO` under `L14`).
- **Canonical English Notices**: For full third-party details, sparse-checkout rules, and `L01`–`L29` (29) four-layer commercial checks, see [`codes/chapters/ch00/THIRD_PARTY_EN.md`](codes/chapters/ch00/THIRD_PARTY_EN.md), [`codes/chapters/ch00/upstream/README_EN.md`](codes/chapters/ch00/upstream/README_EN.md), and [HB-06](codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).
