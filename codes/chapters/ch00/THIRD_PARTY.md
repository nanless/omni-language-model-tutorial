# 第三方组件、公开数据与许可边界声明（THIRD_PARTY.md）

🌐 **简体中文** ｜ [English](THIRD_PARTY_EN.md)

本仓库原创代码、教学内核、脚本与测试采用 **MIT 许可证**（[`LICENSE`](../../../LICENSE)）；原创教材正文、研究手册与教学插图采用 **CC BY-NC-SA 4.0 许可证**（[`LICENSE-DOCS`](../../../LICENSE-DOCS)）。根目录概览声明见 [`THIRD_PARTY.md`](../../../THIRD_PARTY.md)。

所有随仓打包的第三方组件与后续引入的公开短语音锚点均严格保留其原始许可条款，绝不重新许可：

| 资产路径 | 来源项目 | 原始许可 | 备注与核验边界 |
|---|---|---|---|
| `scripts/vendor/mathjax-3.2.2/` | MathJax 3.2.2 SVG + WOFF 字体 | **Apache-2.0** | 保留原始 `LICENSE` 文本；`build_pdf.py` 对 7 个活跃 SVG/SRE/度量字体文件逐字节核验 SHA-256，对 `LICENSE` 与 22 个旧版 WOFF 字体做存在性与非空校验 |
| `scripts/vendor/mathjax-3.2.2/a11y/sre.js` 与 `sre/mathmaps/` | Speech Rule Engine (SRE) 4.0.6 | **Apache-2.0** | 保留原始 `SRE-LICENSE`；提供合订本 PDF 公式英文无障碍朗读说明 |
| `assets/audio/real_voice/`（9 段 `rv_00{1..3}_{20,50,80}.wav` 与 `MANIFEST.json`） | Internet Archive LibriVox `sestinas_1808_librivox` | **Public Domain Mark 1.0** | 9 段 2.4 秒 16 kHz 单声道真人朗读切片（约 0.66 MiB），随仓提供独立溯源清单与 SHA-256 核验 |
| `assets/audio/real_voice/downloaded/`（18 段真实母源 WAV，含 [`speech_sources.json`](../../../assets/audio/real_voice/downloaded/speech_sources.json) 与 [`scene_sources.json`](../../../assets/audio/real_voice/downloaded/scene_sources.json)） | LibriVox、Wikimedia Commons、ESC-50 / Freesound、CWRU 轴承数据中心 | **Public Domain Mark 1.0 / CC0 1.0 / CC BY 3.0 / CWRU 学术公开源** | 10 段中英文真实人声（1.24 MiB）+ 8 段真实环境、音乐、鸟鸣与 CWRU 机械轴承振动（0.98 MiB），合计 2.22 MiB，16 kHz 单声道 PCM16，供全书 18 套章节音频生成器确定性加工，完整逐文件溯源与实测 SHA-256 见下表 |
| `codes/chapters/ch00/SOURCES.lock.json`（v2.1）登记的 268 个上游项目 | 各自官方 GitHub / Hugging Face 组织（覆盖 Cat 1–Cat 9，含第 17 章 4 个离散扩散仓库 `C2-44`–`C2-47`） | 按条目分栏列明（代码许可 × 权重许可 × 数据/依赖备注） | 268 仓全部锁定实测 40 位提交 SHA、0 仓 `unverified_upstream`，按五级许可门禁由 [`upstream/fetch_upstreams.py`](upstream/fetch_upstreams.py) 按需稀疏拉取且不随仓打包源码或权重：默认允许 `permissive` 197 仓 + `weak_copyleft` 4 仓 = 201 仓，显式授权隔离 `strong_copyleft` 2 仓 + `non_commercial_research` 65 仓 = 67 仓；其中 `strong_copyleft` 含 `C9-08 Plachtaa/seed-vc`（GPL-3.0）与 `C4-07 unslothai/unsloth`（AGPL-3.0 Studio/CLI），须传 `--allow-copyleft`，非商研究仓须传 `--allow-non-commercial`；自动注入 `GIT_LFS_SKIP_SMUDGE=1` 与 42 条二进制稀疏排除规则；商业使用前请逐层核对 `L01`–`L25` 代码、权重、训练语料及内嵌依赖许可 |
| 规划中 16 段真实短音频锚点（随第 15 章 `§15.1.2` 与 HB-05 规范定义） | 仅限 CC0 或 CC-BY-4.0 公开语料 2～4 秒摘录 | **CC0 / CC-BY-4.0** | 引入时必须同步登记原始文件 URL、SHA-256、裁剪起止秒数与完整署名 |

## 随仓 18 段真实音频母源逐文件溯源表（`assets/audio/real_voice/downloaded/`）

全部 18 段母源统一为 16 kHz 单声道 16-bit PCM WAV（合计 **2,324,312 字节**，约 **2.22 MiB**），每段文件均保留原始版权与许可声明，绝不重新许可；下表 SHA-256 与磁盘文件及两份 JSON 溯源清单逐字节一致。

### 1. 10 段中英文真实人声母源（[`speech_sources.json`](../../../assets/audio/real_voice/downloaded/speech_sources.json)，1,299,960 字节 / 1.24 MiB）

| 文件名（时长） | 原始来源与署名 | 原始许可协议 | 原始链接 | SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `zh_female_clean.wav`（3.76 s） | LibriVox `panghuang_1910_librivox`（鲁迅《徬徨·祝福》，Tina Ding 朗读，`panghuang_01_lu_128kb.mp3` @ 34.78 s） | Public Domain Mark 1.0 | [archive.org 源文件](https://archive.org/download/panghuang_1910_librivox/panghuang_01_lu_128kb.mp3) | `6f72a391456192ef42e55e3cbdcc867d7a833508b0fe7a76fe9e6a3236508423` |
| `zh_male_clean.wav`（3.96 s） | LibriVox `cowherd_and_weaver_girl_2007_librivox`（《牛郎織女傳》Ch.01，Guomin Do 朗读，`cowherdweavergirl_01_zhu_128kb.mp3` @ 79.42 s） | Public Domain Mark 1.0 | [archive.org 源文件](https://archive.org/download/cowherd_and_weaver_girl_2007_librivox/cowherdweavergirl_01_zhu_128kb.mp3) | `0a9b16cd11b01336869a161ee729bad65b6f73352b1a9f3144a9df6cfb438186` |
| `zh_four_tones.wav`（4.44 s） | Wikimedia Commons `File:Zh-pinyin_tones_with_ma.ogg`（普通话四声 `mā má mǎ mà`，Peter Isotalo / User:Karmosin，0.00 s） | CC BY 3.0 | [Wikimedia 源文件](https://upload.wikimedia.org/wikipedia/commons/6/64/Zh-pinyin_tones_with_ma.ogg) | `e2dd43c50056c636e45b17069c2a533f7170846f9efe2bebc7208e8d1e46a604` |
| `en_female_clean.wav`（3.83 s） | LibriVox `spc203_2005_librivox`（Lewis Way *Borodino*，Sonia 朗读，`spc203_borodino_ss_128kb.mp3` @ 77.49 s） | Public Domain Mark 1.0 | [archive.org 源文件](https://archive.org/download/spc203_2005_librivox/spc203_borodino_ss_128kb.mp3) | `972915420437b39e0614a938f62d7ba108aa08daee73eccda3baa413c57d718f` |
| `en_male_clean.wav`（4.19 s） | LibriVox `adventuressherlockholmes_v4_1501_librivox`（柯南·道尔《福尔摩斯探案集》Ch.01，David Clarke 朗读，39.72 s） | Public Domain Mark 1.0 | [archive.org 源文件](https://archive.org/download/adventuressherlockholmes_v4_1501_librivox/adventuresofsherlockholmes_01_doyle_128kb.mp3) | `d8391a25dc18dfd5c837eeec698fb4bd245a74048514cf6556430633084976b7` |
| `en_expressive_fast.wav`（4.12 s） | LibriVox `adventures_of_tom_sawyer_1402_librivox`（马克·吐温《汤姆·索亚历险记》戏剧版 Ch.01，Full Cast，79.06 s） | Public Domain Mark 1.0 | [archive.org 源文件](https://archive.org/download/adventures_of_tom_sawyer_1402_librivox/adventuresoftomsawyer_01_twain_128kb.mp3) | `193429a316ee4d0e6c35602a2b8de6382aadde473925b3e7798374d8f17aa286` |
| `en_calm_slow.wav`（4.58 s） | LibriVox `spc203_2005_librivox`（Ambrose Bierce *Contemplation*，Dale Grothmann 朗读，`spc203_contemplation_dg_128kb.mp3` @ 38.36 s） | Public Domain Mark 1.0 | [archive.org 源文件](https://archive.org/download/spc203_2005_librivox/spc203_contemplation_dg_128kb.mp3) | `009ed77caf33582feb3c1b8fd48f30d817397b884ddeb380d17c9ca3cce71bcd` |
| `en_speaker_b_clean.wav`（3.63 s） | LibriVox `spc203_2005_librivox`（Nannie Rebecca Glass *Answered*，Bruce Kachuk 朗读，`spc203_answered_bk_128kb.mp3` @ 40.79 s） | Public Domain Mark 1.0 | [archive.org 源文件](https://archive.org/download/spc203_2005_librivox/spc203_answered_bk_128kb.mp3) | `3dbf35dcfafbd63259de976c589b53f43f1ca6268c96361b2440341d8c9975ab` |
| `zh_speaker_c_clean.wav`（3.46 s） | LibriVox `truestoryahq_1612_librivox`（鲁迅《阿Q正传》Ch.01，Vivienne Wong 朗读，`trueQ_01_lu_128kb.mp3` @ 48.60 s） | Public Domain Mark 1.0 | [archive.org 源文件](https://archive.org/download/truestoryahq_1612_librivox/trueQ_01_lu_128kb.mp3) | `ae1354cb0837979d4d0ed7617d6a649ca2102451e4f6da4be14c8f35e0e08b30` |
| `en_conversational_pause.wav`（4.64 s） | LibriVox `twainsspeechesv2_1704_librivox`（*Mark Twain's Speeches, Part 2* 002，John Greenman 朗读，73.32 s） | Public Domain Mark 1.0 | [archive.org 源文件](https://archive.org/download/twainsspeechesv2_1704_librivox/twainsspeechesv2_002_twain_128kb.mp3) | `9360b5674704cdc11c0f9e0342fbcd5c91933c5dadecaca21f5a4297678cc33b` |

### 2. 8 段真实环境、音乐、鸟鸣与 CWRU 机械轴承母源（[`scene_sources.json`](../../../assets/audio/real_voice/downloaded/scene_sources.json)，1,024,352 字节 / 0.98 MiB）

| 文件名（时长） | 原始来源与署名 | 原始许可协议 | 原始链接 | SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `env_rain_real.wav`（4.00 s） | ESC-50 `1-21189-A-10.wav`（源自 Freesound `#21189` *Louisiana Rain 1.wav*，uberhuberman 录制，0.50 s） | CC0 1.0（ESC-10 子集另注 CC-BY-3.0） | [ESC-50 源文件](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-21189-A-10.wav) | `9ce405819279680b46b5495a3c801e5e3b0d4ce450f2426c2cfa5731d8b5dd68` |
| `env_alarm_siren_real.wav`（4.00 s） | ESC-50 `2-70936-A-42.wav`（源自 Freesound `#70936` *police.wav*，guitarguy1985 录制，0.50 s） | CC0 1.0 | [ESC-50 源文件](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/2-70936-A-42.wav) | `21f5a911a0b5ce4f017503357377a884fed07e3b0d4525212799bbe35ab60e16` |
| `env_cafe_babble_real.wav`（4.00 s） | Wikimedia Commons `File:Restaurant_ambience.ogg`（餐厅人群环境声，stephan 录制，36.00 s） | Public Domain | [Wikimedia 源文件](https://upload.wikimedia.org/wikipedia/commons/b/b5/Restaurant_ambience.ogg) | `030b5b8a81dcfd30d00141a47856114fb2217fee6fe12aaf4ba530420554f3cb` |
| `music_harmonic_real.wav`（4.00 s） | Wikimedia Commons 巴赫《平均律》第 1 册 BWV 846 前奏曲（Kimiko Ishizaka 演奏，96 kHz 降采 16 kHz，84.00 s） | CC0 1.0 | [Wikimedia 源文件](https://upload.wikimedia.org/wikipedia/commons/b/b6/Kimiko_Ishizaka_-_Bach_-_Well-Tempered_Clavier%2C_Book_1_-_01_Prelude_No._1_in_C_major%2C_BWV_846.ogg) | `cdec11ef7d63286b3114e3c10df1f9acd180b95dc262735f684a3a6c4d3f8a16` |
| `music_percussion_real.wav`（4.00 s） | Wikimedia Commons `File:Ceramic_Djembe.wav`（陶瓷非洲鼓节奏，RutgerMuller 录制，96 kHz 降采 16 kHz，0.50 s） | CC0 1.0 | [Wikimedia 源文件](https://upload.wikimedia.org/wikipedia/commons/d/de/Ceramic_Djembe.wav) | `665a3ba3ec301353664f6d522b9afc2b7ee19de46c5d82276aadb6e8d5c93ed9` |
| `bio_birdsong_real.wav`（4.00 s） | Wikimedia Commons `File:Common_Nightingale's_song_2.ogg`（野生夜莺鸟鸣，Digweed1 录制，保留 4–8 kHz 高频，26.00 s） | CC0 1.0 | [Wikimedia 源文件](https://upload.wikimedia.org/wikipedia/commons/9/91/Common_Nightingale%27s_song_2.ogg) | `ea58dff0eb986c212fa02c50ea6b1392fd94598a0533f43e4888936548765dbe` |
| `ind_machine_healthy_real.wav`（4.00 s） | CWRU Bearing Data Center `Normal_0`（`97.mat` / `X097_DE_time`，48 kHz 驱动端 0 HP / 1796 RPM，3:1 抗混叠降采 16 kHz，0.50 s） | CWRU 学术公开研究数据 | [CWRU 数据页](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) / [97.mat](https://engineering.case.edu/sites/default/files/97.mat) | `c0ea32957c0b1ed91147ef08288a455d0f7470349aacff3da0fdb7b3b35c67a7` |
| `ind_machine_fault_real.wav`（4.00 s） | CWRU Bearing Data Center `OR007@6_0`（`135.mat` / `X135_DE_time`，0.007 in 外圈 6 点钟故障 0 HP / 1796 RPM，3:1 降采 16 kHz，0.50 s） | CWRU 学术公开研究数据 | [CWRU 数据页](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) / [135.mat](https://engineering.case.edu/sites/default/files/135.mat) | `867e7bc6a742f7d56ac7af9bd764578d0b3002605b36dca13982d88f65f5e0c5` |
