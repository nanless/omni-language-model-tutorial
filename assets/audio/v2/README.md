# Audio Pack v2 音频资产包

🌐 **简体中文** ｜ [English](README_EN.md)

本目录存放全书第二代音频资产包（`omni_audio_pack_v2`），与既有真实录音目录 [real_voice](../real_voice/) 并行共存、互不覆盖。

## 核心数字与来源分层

清单 [MANIFEST_V2.json](MANIFEST_V2.json) 共索引 **37 段** `16 kHz / 16-bit PCM` 音频，其中本目录新建 **23 段** WAV，只读复用既有真声母源 **14 段**（位于 `assets/audio/real_voice/downloaded/`）：

| 来源层级（`provenance_tier`） | 段数 | 含义与边界 |
| --- | ---: | --- |
| `real_public_archive` | 14 | 直接复用既有 CC0 / Public Domain / CC-BY / 公开学术真实录音，原文件未改动 |
| `real_derived_dsp` | 4 | 仅对真实公开母源做确定性裁剪、重排或淡入淡出（咖啡馆 3.20 s 底噪、120 BPM 真实陶鼓节拍环、0 ms / +120 ms 音画同步对照） |
| `controlled_tts_demo` | 19 | 使用本机 macOS 离线语音合成器（`say`）配合确定性 FFmpeg / NumPy 声学处理生成的现代教学对照音轨；按真实来源如实标注，绝不冒充真人录音 |

全部 37 条记录均遵守宽松许可白名单（Public Domain、CC0、CC BY、MIT、公开学术轴承数据），不含任何 NC 或 GPL 条款。

## 目录与场景清单

### 1. Hero Clip 双轨组（`hero/`，共 5 段，严格 3.200 s）

所有 5 段均为精确 `51200` 采样点（`3.200000 s @ 16 kHz`）：

- `hero_zh_cafe_clean_3200ms.wav`：现代中文口语干声（“请帮我取消四十二号订单，嘶——算了，还是送到三楼咖啡馆吧。”），覆盖普通话四声、高频擦音 `s/sh/x`、数字与句中停顿改口。
- `hero_cafe_noise_3200ms.wav`：从 Public Domain 真实咖啡馆录音 `env_cafe_babble_real.wav` 截取的 `[0.40 s, 3.60 s]` 稳态底噪。
- `hero_cafe_mix_snr10db.wav`、`hero_cafe_mix_snr5db.wav`：与干声严格共享同一 `export_gain` 的线性混音（实测 SNR 分别精确锁定在 `+10.0 dB` 与 `+5.0 dB`）。
- `hero_en_cafe_clean_3200ms.wav`：平行英文 3.200 s 干声，供英文教程对应使用。

### 2. 六大教学场景套件（`scenes/`，共 18 段）

1. **反讽与真诚同句对照（4 段，中英各 1 组）**：`sarcasm_{zh,en}_{sincere,ironic}.wav`。同句同说话人，真诚版短促高扬、反讽版带前导轻叹与拖长降调停顿，时长比 `> 2.5×`，中位基频拉开 `> 130 Hz`。
2. **同句四情对照（4 段，同一说话人）**：`emo_same_text_{sad,neutral,happy,angry}.wav`，文本完全一致（“今天下午三点在会议室讨论新方案。”）。三项物理量严格单调分离：时长 `sad > neutral > happy > angry`，基频中位数与基频 IQR 均呈 `sad < neutral < happy < angry`。
3. **双人全双工分轨对照（3 段立体声，`Ch0=用户 / Ch1=助手`）**：
   - `duplex_backchannel_hold_stereo.wav`：用户插话短回馈“嗯嗯”，助手不停嘴继续播报；
   - `duplex_bargein_yield_stereo.wav`：用户抢话改地址，助手在 `<= 200 ms` 内迅速停嘴让权；
   - `duplex_echo_self_interrupt_stereo.wav`：用户侧无真人发言，仅漏入 `+45 ms / -8 dB` 扬声器回声，触发助手两次误自打断。
4. **播音级密集擦音干声（2 段）**：`broadcast_sibilant_{zh,en}.wav`，4–8 kHz 高频擦音能量占比均 `> 22%`，用于检验 INT4 声码器擦音塌陷。
5. **紧迫语音急停指令（2 段）**：`estop_urgent_{zh,en}.wav`（中英文急停指令叠加 CWRU 真实故障轴承背景声，`+3.0 dB` 活跃语音信噪比）。
6. **精确 120 BPM 真实打击乐与音画同步（3 段）**：`music_120bpm_beat_real.wav`（取自 CC0 真实陶鼓 `music_percussion_real.wav` 单次鼓击，按严格 `500.0 ms = 8000` 采样点重排为 8 拍 4.000 s 循环），以及严格共享增益的 `av_sync_0ms.wav` 与 `av_sync_plus120ms_desync.wav`（波形互相关精确滞后 `+120.0 ms = +1920` 采样点）。

## 统一工程契约与校验命令

所有新建 WAV 均满足 `16000 Hz PCM16`、整段 RMS 落在 `-18.0 ± 1.5 dBFS`、峰值 `<= 0.85` 零削波、首尾 `15 ms` 半余弦淡入淡出且端样点严格归零，且同 `group_id` 成员共享唯一 `export_gain`。

```bash
# 重新确定性构建资产包（需 macOS `say` 与 `ffmpeg`）
.venv/bin/python scripts/build_audio_pack_v2.py

# 纯离线只读核验清单与哈希（无需 `say`/`ffmpeg`）
.venv/bin/python scripts/build_audio_pack_v2.py --check

# 执行全量声学与许可门禁审计（纯 Python + NumPy）
.venv/bin/python scripts/audit_audio_v2.py

# 运行单元测试
.venv/bin/python -m unittest tests/test_audio_pack_v2.py -v
```
