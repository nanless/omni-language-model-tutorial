<a id="top"></a>

# 双声道静音回放与分层验证

[English](#english) · [回到课程站导读](../chapters/00_overview.md) · [正文第 18～19 章素材（底层兼容目录 `ch11`）](../codes/chapters/ch11/audio/MANIFEST.json) · [运行记录](../reports/replay_duplex.json) · [回放脚本](../scripts/replay_duplex.py)

把系统声道静音 200 ms，用户声道会被误切吗？取正文第 18～19 章（底层兼容目录 `ch11`）第 5 段基于真实母源加工的双声道回馈词对照作正对照，在音频的 1.30～1.50 s 内，右声道有 3,200 个非零采样点。第 6 段在同一窗口已经静音。正确的调度会改变第 5 段右声道，同时保留两段左声道和第 6 段的全部样本。

## 复跑

在仓库或解压后的课程包根目录使用项目虚拟环境。仅复跑这组实验时，Python 3.12 以上和 NumPy 即可。第一条只用 Python 计算期望，第二条只读核对已存记录。第三条实际启动静音无头浏览器，另需 Node.js 22 或更高版本和 Chrome 或 Chromium。自定义浏览器路径可设置 `CHROME_BIN`。新记录使用未占用的文件名。

~~~bash
.venv/bin/python scripts/replay_duplex.py
.venv/bin/python scripts/replay_duplex.py --check reports/replay_duplex.json
.venv/bin/python scripts/replay_duplex.py --browser --save replay-local.json
.venv/bin/python scripts/replay_duplex.py --check replay-local.json
# 仅源码仓库包含单元测试
.venv/bin/python -m unittest tests.test_replay_duplex
~~~

脚本先核对清单和每条记录的采样率、声道数及用户与系统的左右顺序，再核对每个文件的 44 字节标准 PCM 头、位宽、帧数、时长与字节数。仅接受正文第 18～19 章（底层兼容目录 `ch11`）生成器的这一组格式。存档日期须精确到秒，采用 UTC 的 `YYYY-MM-DDTHH:MM:SS+00:00` 格式。

使用独立临时配置，页面离线。两路只接入内存中的 `OfflineAudioContext`，不请求麦克风、不接系统输出。解码前用一段覆盖全部 65,536 个有符号 PCM16 码值的内存 WAV 标定浮点到整数的回转。负数乘 32,768，非负数在 32,767 与 32,768 中选唯一可逐码还原的比例，无法唯一判定时停止。该转换对所有试次固定，未按音频峰值调整增益。

每段 16 kHz 双声道 WAV 有 51,200 帧。两个条件都在开头加入 320 帧静音。直通条件保留源文件的两路数据。在静音条件下，源文件系统声道的帧区间 `[20800, 24000)` 置零，带延时的浏览器调度区间是 `[21120, 24320)`。Python 直接切片，浏览器对右声道调度增益再合并双声道，对 51,520 帧交错 PCM16 小端数据计算 SHA-256。任何声道的一个样点差异就能改变比较结果。这里的 20 ms 是预先设置的延时，不能据此报告设备延迟或 RTF。

## 本次记录

| 层级 | 输入与状态 | 可据此判断的内容 |
|---|---|---|
| 计算参考 | 十段公开双声道对照 WAV，两种条件，共 20 条期望 | 直接切片的样本和摘要，故障数不适用 |
| 浏览器软件回放 | 2026-12-25，macOS，Chrome 159.0.8154.113，页面离线，第一段两种条件预热各一次 | 预热一致。正式 20 次渲染均匹配，0 次摘要不符。静音改变了第 3、5、7、9 段，其他 6 段原已静音 |
| 硬件回放 | 未验证 | 设备回声、实际路由、扬声器停止时刻均未知 |
| 真人会话 | 未验证 | 无听感、意图判断或任务成功率结论 |
| 辅助技术 | 未验证 | 无读屏、实体键盘或移动触摸结论 |

`simulation.inputs` 与 `browser.rows` 同序。每行的 `through`、`gated` 分别是直通和静音条件的摘要。预热另记，不计入正式分母。本次额外用临时副本移除静音动作，测得 4/20 项不符。把系统声道误接到左路时，预热即失败。只有完整运行且逐项一致才会通过 `--check`。检查存档只验证内容与本地参考的一致性，无法独立证明执行者、日期或浏览器版本，复验运行请用 `--browser`。校验器拒绝在这份软件记录中填入硬件、真人和辅助技术的通过声明。

## 实机、真人和辅助技术另表登记

对每次独立试验填写下表的一份副本，保存在受控位置。未执行时保留“未验证”，事件数和故障数留空。不用零替代缺测，不把软件回放成功计入其他层的分母。

| 项目 | 需记录的条件或观测 |
|---|---|
| 各层共用 | 日期、任务、对照、输入来源与摘要、版本、设备类别、时钟与同步、预热次数、网络条件、故障定义、事件总数、故障数、失配及缺测原因 |
| 硬件回放 | 目标扬声器或耳机，采样率、帧移、声路增益、回声参考与同步误差。用标注的打断时刻和最后播出样点复算停播延迟，失联或缺少回执的事件另列。见 [HB-07 §2.4](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#sec-2-4) |
| 真人会话 | 采集前明确同意、退出方式和删除期限，指定删除责任人。默认不保留姓名、原声、对话内容和设备标识。按同面板匿名配对统计，保留人数、缺失量与置信区间，见[试听记录](audio-listening.md) |
| 辅助技术 | 系统、应用、读屏工具版本，输入方式和目标步骤。逐项记录焦点顺序、控件名称、状态播报、触控路径与失败步骤。若有真人参与，先执行同意与最小留存流程 |

## English

[简体中文](#top) · [Course Home](../chapters_en/00_overview.md)

Use the commands above to compute the reference, check the saved record or perform a fresh run. Only `--browser` launches Chrome or Chromium and needs Node.js 22+. A new temporary profile renders the ten real-source-derived stereo contrast files from Chapters 18–19 (legacy physical package `codes/chapters/ch11/audio/`) in an offline page. The graph connects only to an in-memory destination. The probe calibrates the decoder with all 65,536 PCM16 codes before warming both paths once with the first clip.

Both paths add 320 silent frames at 16 kHz. The second path also mutes the right channel for source frames `[20800, 24000)`. The browser schedules this at output frames `[21120, 24320)`. The software run matched all 20 interleaved PCM16LE digests. Clip 5 changes by 3,200 system samples. Clip 6 is already silent in the window. The imposed delay is a scheduling input. It supplies no hardware latency or real-time performance measurement.

Leave hardware playback, human conversation and assistive technology unverified in this record. Keep separate field records for each, including date, inputs, device and route, sample rate, synchronization, warm-up, network conditions, event counts, faults and missing observations; see [HB-07 §2.4](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#sec-2-4) for hardware playback replay rules. Record consent, withdrawal and deletion procedures before any participation, keeping only necessary anonymous aggregates per [audio-listening.md](audio-listening.md#english). Record assistive tool versions and test focus, labels, state announcements and touch separately.
