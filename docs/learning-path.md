# 四站练习 · 每次只改一个条件

[English](learning-path-en.md) · [回到导读](../chapters/00_overview.md#sec-3) · [运行脚本](../scripts/learning_path.py)

> **链接说明**：本页章节链接直接指向仓库源路径 `../chapters/*.md`，便于在 GitHub 与本地编辑器中直接打开；构建静态课程站与 GitHub Pages 网页版时，站点构建器（`scripts/stage_pages.py`）会自动将其映射为对应的 `.html` 页面。

一通查单电话中，助手听完了音频，工具也查到了结果。现在能把结论念给用户吗？先逐站预测，再用返回值说明你还缺哪条证据。最后把同样的判断方法用到鸟鸣上。

## 开始

在仓库或完整解压的课程包根目录操作。脚本只需要 Python 3.10 或更高版本（推荐 3.12+）和 NumPy。先看下方第一条命令的版本。若环境不存在或版本过低，按[前哨](../chapters/00a_quickstart.md)建立环境。Windows PowerShell 把下方的 `.venv/bin/python` 换成 `.venv\Scripts\python.exe`。

```bash
.venv/bin/python --version
.venv/bin/python scripts/learning_path.py --quiz
.venv/bin/python scripts/learning_path.py --quiz --variant
```

输入 A、B 或 C 后按回车。第二轮每站改一个条件。答错时在同一条命令末尾加 `--station 2` 可只重做第二站，编号可选 1～4。去掉 `--quiz` 可直接核对结果。脚本在内存中模拟，不访问订单、不录音、不播放，也不保存答案。

建议为两轮各记三列，分别是**运行前的预测、运行后能确认的事实、仍需补测的量**。做完再看下方说明。

## 1　合成元音，什么时候收齐第一组？

先会把采样点换算成毫秒。运行前哨模块，再对照[首响预算](../chapters/01_problem-definition.md#sec-1-4-2)。

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --pool 8
```

默认两帧一组，步进为 20 ms。第一窗长 25 ms，第二窗晚 10 ms 开始，故须收满 35 ms。八帧一组时，步进 80 ms，首组跨度 95 ms。第二轮四帧一组，分别为 40 和 55 ms。以上都没计入排队、计算或传输。若要回答首包何时到达，应记录同一时间基准上的起点与收包时刻。

**若看到 63 组**，再查码本大小。四帧一组的前哨模块与 `quickstart_demo` 都可得到 63 组，前者默认每级有 8 个码字，后者有 4 个。不能仅凭帧数判断运行的是哪个程序。

## 2　打断查单，迟到的结果怎么办？

先看 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) 和[打断条件](../chapters/09_full-duplex-dialogue.md#sec-9-2)，再区分[播放回滚](../chapters/10_voice-agent-engineering.md#sec-10-3-2)与[任务代际](../exercises/ex10_voice-agent-engineering.md#e10-11)。若试听，请先调低音量。第三篇按现行章节顺序 `Ch09 → Ch10` 推进即可：先掌握 `Ch09` 的轮次与打断物理量，再读 `Ch10` 的代际回滚，并在第四篇 `Ch13 §13.3.1 DuplexPO` 衔接在线强化学习对齐。

两块音频在 300 和 500 ms 结束，停止播放时走到 350 ms。按整块回执只保留第一块。第二块已播的 50 ms 不能凭这份回执判断是否被听懂。两轮的播放结果相同，差别在用户请求。

- 将 42 号改成 99 号，主任务从第 1 代进入第 2 代。即使 42 号查询成功，其结果也已过期。
- 仅在旁路询问配送规则，主任务仍是第 1 代，可以接收 42 号结果。接收后能否出声，还要看谁有话轮。

**若停播后又报旧单**，同时查播放器残留与回包代际。`E10-11` 用航班改签演示同一规则，这里改用订单，还把旧结果放到新结果之后送达。

## 3　逐字听对，意图就一定对吗？

复习[反讽例题](../exercises/ex01_problem-definition.md#e01-11)和[副语言线索](../chapters/07_audio-understanding-reasoning.md#sec-7-3)。字面正负各半，反讽独立翻转意图，转写无误。只看文本时，比较照字面猜和反着猜的命中率。

反讽占 25% 时照字面猜，对 75%。占 50% 时两种都只对 50%，互信息为 0 bit。占 75% 时反着猜能对 75%，互信息回到约 0.1887 bit。第一种与第三种准确率相同，采用的规则却相反。

**若实测超过这里的上限**，核查反讽和字面是否独立、训练集和测试集是否共享可识别的说话人。该上限只适用于题设分布。

## 4　换到野外录音，峰值能证明什么？

先读[采样](../chapters/00_math-foundations.md#sec-0-1-1)和[鸟鸣混叠](../exercises/ex20_clinical-neuro-and-scientific-acoustics.md#e20-08)。原题用 6200 Hz，直接以 8 kHz 采样得到 1800 Hz。这里用 1 秒整数频率的余弦模拟鸟鸣单音，直接采样，不加抗混叠滤波。程序把频谱峰与折叠公式对照。

6412 Hz 在 8 和 16 kHz 采样下分别得到 1588 和 6412 Hz。改成 9600 Hz 后两次都折叠，分别得到 1600 和 6400 Hz。若原录音已被低通滤波，高频峰可能消失；给 8 kHz 文件升采样也无法恢复丢失的频率。

**如果换了录音设备和地点，识别率同时提高**，这次比较还不能把提升归因于带宽。可从同一批高采样率原录音派生两个版本，记录并统一滤波规则，固定物种划分、识别器和评分方法，逐条比较。先写出这项对照，再考虑收集更多样本。

## 带走一条判断

如果用户说“真快啊”，随后改了订单号，怎样检验助手的答复？应分别核对收包时间、播放进度、工具代际和语气依据。对其中一项的测量不能替代其他三项。

## 结合章节代码与综合实战

完成四站判断练习后，可沿 2.0 渐进动手路径从零 GPU 起步并衔接综合实战：

- **2.0 四步渐进主线**：先用 `.venv/bin/python scripts/omni_lab.py doctor` 完成 10 秒环境自检 → 依次试跑 14 套 `<120` 行可听微玩具（[`codes/toys/`](../codes/toys/README.md)，命令 `.venv/bin/python scripts/omni_lab.py toy 01..14`，含 `toy13` 音频反讽与 `toy14` 评测陷阱）→ 结合 23 册独立习题册（[`exercises/`](../exercises/README.md)，338 道 CLI 习题 + 12 道独立 `CAP-XX` 系统设计大题）与 17 枚交互工具（6 综合实验室 + 11 微仿真器）完成手算与数值核对 → 跑通 4 营零 GPU 实战营（[`workshops/01..04/`](../workshops/README.md)，20 项冒烟测试：`6+3+5+6`，冒烟命令 `.venv/bin/python scripts/omni_lab.py workshop smoke`）。

在此基础上，再按以下四步深入章节代码与端到端工程：

1. **零泄露填空工作台**：按章在 `codes/chapters/ch*/student/`（`ch00`–`ch19`）补全待填函数，运行 `--mode student --check-student`（或 `.venv/bin/python scripts/omni_lab.py check`）校验通过（不会泄露参考数值）；也可用 `--param KEY=VAL` 改变输入条件做对照。
2. **参数化改参试听**：18 套音频生成器全部支持 `--guide --lang {zh,en}`；对 `ch00`、`ch03`、`ch05`、`ch12`、`ch13`、`ch15` 可用 `--custom-*` 将共享增益的 A/B 对比 WAV、`MANIFEST.json` 与离线 `index.html` 播放器导出到 `/tmp/omni_custom_audio/<ch>`，听清采样率、码率、信噪比、丢包与混响的物理影响。
3. **进阶综合实战**：转入 [HB-07 端到端 Voice Agent 与 Omni 微调综合实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)，按 `Stage A–D` 四阶段路线图与六维验收量规推进。
4. **14 天 9 站 `Omni-Mini` 零 GPU 造物主线**：沿导读[14 天通关课表](../chapters/00_overview.md#omni-mini-14d)依次打通 站 1a（`Ch00` PCM/因果注意力）→ 站 1b（`Ch02` 感受野与投影）→ 站 2（`Ch03` RVQ 码本）→ 站 3（`Ch04` CTC 听写）→ 站 4（`Ch05` 1D OT-CFM 发声）→ 站 5（`Ch06` Delay Pattern/TMRoPE）→ 站 6（`Ch09` 五态全双工）→ 站 7（`Ch10` `played_ms` 回滚直连 `HB-07 Stage A`）→ 站 8a/8b（`Ch12–13` 回放膝点/DPO/GRPO）→ 站 9a/9b（`Ch14–15` 帧移 RTF/异构量化与四层许可签收）。
