# 工业音频与语音标注标本库（`assets/annotations/specimens/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录收录 **21 类真实格式工业标注标本（`SPEC-01`～`SPEC-21`，总计 `60,504 B`）**，统一登记于 [`SPECIMENS_MANIFEST.json`](SPECIMENS_MANIFEST.json)（含每份文件的格式标识、任务域、章节映射、核心工程陷阱、来源链接与 `sha256`）。标本按主题分工对应全书 `Vol.5` 的两篇语料与标注核心章节——[第 29 章](../../../chapters/29_corpora-asr-dialects-speaker.md)（9 类：语音识别、强制对齐、多说话人与视听标注）与[第 30 章](../../../chapters/30_corpora-understanding-annotations.md)（12 类：通用声景、音乐、全双工、打包掩码、对齐/RLVR 与安全遥测标注），并与离线微模拟器 [`Sim-21`](../../readme/lab/sim21_token_packing_mask_formats.html?tab=formats) 的 `TAB 4 · AUDIO LEDGER` 联动展示。

## 21 类工业标注标本对照表（`SPEC-01`～`SPEC-21`）

### 一、ASR、对齐、多说话人与视听核心标注（对应 `Ch 29`）

| 标本 ID | 文件 | 格式标识 | 关联章节 | 核心工程陷阱摘要 |
| :--- | :--- | :--- | :--- | :--- |
| `SPEC-01` | [`01_kaldi_utt2spk_text.txt`](01_kaldi_utt2spk_text.txt) | `kaldi_text_dir` | `Ch 06 / Ch 29` | `wav.scp` 末尾管道符 `\|` 流式重采样免磁盘翻倍；`utt_id` 须以 `spk_id` 开头并按 `LC_ALL=C` 排序 |
| `SPEC-02` | [`02_lhotse_cutset.jsonl`](02_lhotse_cutset.jsonl) | `lhotse_cutset_jsonl` | `Ch 23 / Ch 29` | `supervisions[0].start=0.0` 为相对当前 Cut 起点的偏移而非录音绝对时刻；`MixedCut` 零磁盘膨胀动态混噪 |
| `SPEC-03` | [`03_praat.TextGrid`](03_praat.TextGrid) | `praat_textgrid` | `Ch 08 / Ch 29` | `IntervalTier` 相邻区间须满足上一格 `xmax` 严格等于下一格 `xmin`；ARPAbet 末尾 `1/2/0` 标主次重音 |
| `SPEC-04` | [`04_nist_diarization.rttm`](04_nist_diarization.rttm) | `nist_rttm` | `Ch 09 / Ch 29` | 第 5 列 `tdur` 为持续时长而非结束时刻（`end = tbeg + tdur`）；报 DER 须明标 `collar=0.0 s` 含重叠 |
| `SPEC-05` | [`05_stm_ctm_eval.txt`](05_stm_ctm_eval.txt) | `nist_stm_ctm` | `Ch 08 / Ch 29` | STM 第 4～5 列存 `(Begin, End)`，CTM 第 3～4 列存 `(Begin, Dur)`；重叠区置信度骤降提示二次重打分 |
| `SPEC-06` | [`06_ava_vad_audacity.txt`](06_ava_vad_audacity.txt) | `ava_vad_csv_and_audacity_labels` | `Ch 03 / Ch 29` | 拆分带音乐/带噪人声以暴露 BGM 误检；`20 ms` 帧移换算 `f = floor(t_ms / 20)`，严防秒与毫秒混用 |
| `SPEC-08` | [`08_simul_st_subtitles.vtt`](08_simul_st_subtitles.vtt) | `webvtt` | `Ch 08 / Ch 29` | WebVTT 毫秒用句点 `.`（区别于 SRT 的逗号 `,`）；同传延迟 AL/LAAL 依赖 `emit_ms` 与 `read_src_idx` |
| `SPEC-17` | [`17_hotword_bias_ctm_diff.txt`](17_hotword_bias_ctm_diff.txt) | `ctm_hotword_diff_txt` | `Ch 08 / Ch 29 / Ch 32` | 热词偏置须同时评测实体召回与正常词误触发（False Biasing），不可单报激进归一化 WER 掩盖标点反转 |
| `SPEC-18` | [`18_sot_sc_vs_rttm.txt`](18_sot_sc_vs_rttm.txt) | `sot_vs_rttm_txt` | `Ch 09 / Ch 29 / Ch 32` | SOT 按起始时刻展平重叠话语并用 `<sc>` 分隔，但丢失绝对词级时间戳，须与 RTTM 互补 |

### 二、通用音频、全双工、打包掩码、对齐/RLVR、安全与多模态标注（对应 `Ch 30`；`SPEC-20` 跨 `Ch 29 / Ch 30`）

| 标本 ID | 文件 | 格式标识 | 关联章节 | 核心工程陷阱摘要 |
| :--- | :--- | :--- | :--- | :--- |
| `SPEC-07` | [`07_audioset_strong.tsv`](07_audioset_strong.tsv) | `audioset_strong_tsv` | `Ch 10 / Ch 30` | `segment_id` 编码源视频与毫秒起点，支持同时间窗多事件并发（Polyphonic SED），须区分父类与叶节点 |
| `SPEC-09` | [`09_full_duplex_dual_track.jsonl`](09_full_duplex_dual_track.jsonl) | `full_duplex_dual_track_jsonl` | `Ch 18 / Ch 30` | 物理分离左右声道，严格区分 `user_backchannel`（不停播）与 `user_barge_in`（按 `played_ms` 截断上下文） |
| `SPEC-10` | [`10_wds_megatron_interleaved.jsonl`](10_wds_megatron_interleaved.jsonl) | `wds_megatron_varlen_jsonl` | `Ch 23 / Ch 30` | `4.80 s × 12.5 Hz = 60` 音频占位 Token；漏设 `reset_attention_mask` 与 `reset_position_ids` 导致跨样本串台 |
| `SPEC-11` | [`11_thinker_audiocot_mask.json`](11_thinker_audiocot_mask.json) | `thinker_sft_loss_mask_json` | `Ch 24 / Ch 30` | `labels=-100` 仅屏蔽损失反传不阻断前向注意力；音频占位须掩码，末尾 `<\|im_end\|>` 须保留监督 |
| `SPEC-12` | [`12_mcp_played_ms_rollback.jsonl`](12_mcp_played_ms_rollback.jsonl) | `voice_mcp_rollback_jsonl` | `Ch 21 / Ch 30` | `role=tool` 返回段全设 `labels=-100`；打断后按 `played_ms=2840` 裁未播问句并对写工具执行 SAGA 补偿 |
| `SPEC-13` | [`13_dpo_counterfactual_mask.jsonl`](13_dpo_counterfactual_mask.jsonl) | `dpo_counterfactual_jsonl` | `Ch 24 / Ch 30` | 音频置零后 `chosen` 对数概率须骤降 `>= 3.5`，否则判定文本先验捷径并剔除，配 NLL 锚定防似然位移 |
| `SPEC-14` | [`14_rlvr_tiou_rubrics.jsonl`](14_rlvr_tiou_rubrics.jsonl) | `rlvr_rubrics_jsonl` | `Ch 26 / Ch 30` | 确定性 tIoU 消除裁判漂移；负向扣分（`-0.60` 幻觉 / `-0.50` 遮音捷径）与 Dr. GRPO 去长度归一抑制废话刷分 |
| `SPEC-15` | [`15_redteam_ssj_partialspoof.jsonl`](15_redteam_ssj_partialspoof.jsonl) | `redteam_partialspoof_jsonl` | `Ch 27 / Ch 28 / Ch 30` | 越狱探针绑定同模板良性对照防“听不懂式伪安全”；局部篡改须报 `20 ms` 帧级 Segment EER 与校准 `minDCF` |
| `SPEC-16` | [`16_webrtc_sip_ms_events.jsonl`](16_webrtc_sip_ms_events.jsonl) | `webrtc_sip_telemetry_jsonl` | `Ch 18 / Ch 21 / Ch 30` | 单墙钟对齐 `jitter_ms`、`aec3_erle_db` 与 `vad_prob` 识别假打断，并用 `epoch` 拦迟到旧包 |
| `SPEC-19` | [`19_music_jams_abc.jams`](19_music_jams_abc.jams) | `jams_json_with_abc_midi` | `Ch 10 / Ch 30 / Ch 32` | 按 JAMS namespace 存储转调（`6.0 s C->D`）与 `3/4` 拍拍点，补齐纯语音编码器的乐理盲区 |
| `SPEC-20` | [`20_avsr_25fps_lip_roi.json`](20_avsr_25fps_lip_roi.json) | `avsr_lip_roi_sync_json` | `Ch 09 / Ch 29 / Ch 30 / Ch 33` | `25 fps` 对应 `16 kHz` 下每帧 `640` 采样点；唇部 ROI 在无 $f_0$ 耳语时救场并拦截 `+240 ms` 画外音视觉劫持 |
| `SPEC-21` | [`21_tts_tn_g2p_ssml.xml`](21_tts_tn_g2p_ssml.xml) | `w3c_ssml_1_1_xml` | `Ch 17 / Ch 30 / Ch 35` | 日期/货币/电话 TN 与多音字 G2P 决定发音准确度，W3C SSML `<phoneme>` 提供确定性生产热修逃生口 |

## 关联入口

- 标本总清单：[`SPECIMENS_MANIFEST.json`](SPECIMENS_MANIFEST.json)
- 交互式格式与掩码对照工作台：[`Sim-21 · Varlen Packing、labels=-100 与音频账本`](../../readme/lab/sim21_token_packing_mask_formats.html?tab=formats)
- 对应正文章节：[第 29 章 · 语音识别、方言、多说话人与视听语料及 9 类工业标注](../../../chapters/29_corpora-asr-dialects-speaker.md)、[第 30 章 · 通用声景、音乐、副语言、全双工、安全语料及 12 类工业标注](../../../chapters/30_corpora-understanding-annotations.md)
