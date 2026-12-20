# 《全模态与语音语言模型教程》第 2 轮全书正确性·完整性·冗余·初学者友好性深度复审与再改版总蓝图

> **文档状态**：**Stage A 全景只读深查与跨槽独立红队核验 100% 完成**（Wave 1 `10/10` + Wave 2 `10/10` + Wave 3 `10/10` 共 **30 路子代理会话** + Carbon 主线程一手源码/实跑/联网核验全部闭环；**零修改任何受控资产，等待监工审阅批准后进入 Stage B 施工**）
> **接续与诚实溯源声明**：
> - 前序审计会话（PID 16226）完成 Wave 1（`10/10`）并落盘初版底稿（`11,152` B，SHA-256 `8575320c8401eacad9b3b8a9354069f6bbc72b1dbf769b4e8904d5cb35da1177`），在回收 Wave 2 时遇宿主同步中断；
> - 当前 Carbon 主会话（`c_554e1248ac9cf015`）严格按监工规程接管：**零继承任何未落盘的远程中间宣称**，先对既有 Wave 1 落盘线索逐项执行宿主一手源码与 Python/Node 实跑回读核验（见 §1.2），随后**从零重新派发完整 Wave 2（`10/10`）全资产执行与多模态目检层**，再**100% 交叉轮换分域派发 Wave 3（`10/10`）跨槽独立红队证伪与一手外源核验层**，每波按完成批次实时增量落盘。
> **审查基准**：唯一分支 `main`，`HEAD = origin/main = 58d4189a322860809f12f8ae3ce4170315cd7840`（全部 **`1,223` 项** `git ls-files` 受控资产；宿主 Mac 与云端只读快照 `/working_dir/round2_reaudit_58d4189` 逐文件聚合 SHA-256 精确一致：`7f44ec3279646834f2d1dde7482ac4255d6225d556e5275fbe886a2862d1a2df`）
> **已发布 v4 PDF/UA-1 合订本基线指纹**：
> - 中文合订本 `dist/omni-lm-tutorial.pdf`：`42,601,795` B（`1,294` 页，`632` 书签，`22,182` `/Formula /ActualText`，`/SourceDigest = f422ef1d6222`），SHA-256 `e9a697844bc176443a73773202248f7df27f87834c18223e5133e32e777d5caf`
> - 英文合订本 `dist/omni-lm-tutorial-en.pdf`：`40,686,648` B（`1,350` 页，`632` 书签，`21,336` `/Formula /ActualText`，`/SourceDigest = 77a70ad3a385`），SHA-256 `93ff9dae852c8bb997cfdfb35a8a872fc6612e7cdd97383e04fc7f88d29a8c96`
> **首席施工架构师**：Gemini Carbon（北极星准则：面向初学者的一流教材——结构清晰、详略得当、由浅入深、内容丰富准确、文风平实克制、配图美观零重叠）

---

## 0. 执行摘要与 `1,223` 项受控资产全景覆盖总表

### 0.1 总体质量诊断结论

经过对 `HEAD = 58d4189` 全部 **`1,223` 个受控文件** 的三波次（30 路子代理 + 主线程一手复算）无死角深查：

1. **核心数学、算法核与工程底座高度扎实**：
   - 全书 `58` 个 `core/*.py` 教学算法核、`23` 套实验 CLI（`338` 道双语教材习题 + `4` 道 CLI 扩展实验）、`48` 项 `student/` 零泄露填空工作台、`112` 段合成 WAV、`6` 个双语离线浏览器实验室、`251` 个许可证分层上游锁仓、`1,131` 条加密证据行锁、以及双卷 `2,644` 页 PDF/UA-1 合订本的字体嵌入/书签/公式朗读树均通过严格实跑与对账检验；**`338/338` 道中英习题的“最终答案”核心指标实现零中英实质数值矛盾**。
2. **本轮跨越自动门禁盲区，新捕获并坐实 `52` 项真实问题与改进项（`2` 项 `P0` + `24` 项 `P1` + `26` 项 `P2`），同时严谨证伪剔除 `7` 项假阳性怀疑**：
   - **`P0` 阻断与红线级（`2` 项）**：① 压轴实战手册 `HB-07`（中英）锁定 `pipecat-ai==0.0.68` 却导入 `0.0.82/0.0.102+` 的 `LLMContextAggregatorPair`/`LocalSmartTurnAnalyzerV3`，且沿用 `>=1.3.0` 已弃用的 `PipelineTask`/`PipelineRunner`（与 `HB-04` 的 `1.18.0` 直接冲突，按册实操必报错阻断）；② `Ch19:193`（EN `L190`）引用 2023 *Nature* 双篇脑机语音里程碑（Willett `62 WPM`、Metzger `78 WPM`）漏报词错率 WER（`9.1%/23.8%` 与 `25%`）、词表规模（`50/125k` 与 `>1,024`）及 `n=1` 受试者，违反 `AGENTS.md §3` 定量八要素红线。
   - **`P1` 实质技术/教学/视觉/搜索/排版缺陷（`24` 项）**：涵盖 `Ch05_en:800`（`E05-01`）要求英文读者手算十六进制 Unicode 码点的反初学者伪翻译事故；`Ch01:885` 中文误将 VERA（`GPT-5` vs `GPT-realtime`）写成“同一底座”；`00_math:462` 残留“前三个核心支柱”；`Ch08` vs `Ch09` vs `fig136` 跨章 ITU-R BT.1359-1 符号方向反转；`Ch10 §10.4.4` 漏写 `DAPO`/`CISPO` 移除 KL 项（$\beta_{\mathrm{KL}}=0$）及 `fig123` `$\hat{A}_j + k_3$` 正负号写反；`Ch06`（中英）与 `Ch10_en` 共 3 处 `<details>` 内外原句逐字重复；`Ch21` 速查表错绑与 `verify_appendix_b.py` 8 卡片撞名 12 习题；`ch14 E14-15` `try_it` `(+0.81)` vs `0.7619` 笔误；`ch09` 改参输出 `"matched_bands_ab_of_16": 36`；全书 `12` 题把 `arm64` BLAS 机器精度尾数写死到 3 位有效数字；`Ch13` 缺失 `QuaRot`/`SpinQuant` 旋转消群值与 `KIVI` 非对称 KV 量化；`Ch14` 缺失 ASR 配对自助法/MAPSSWE 与 `ITU-R BS.1534-3` MUSHRA 锚点后筛规范；`Ch10 §10.4` 变体过载、`Ch11↔Ch12` 四大主题跨章重复与 `Ch15/16/19` 零综述折叠（及 `Ch19` 缺双轨阅读盒）；`docs/learning-path-en.md` 漏译末节；`site_search.js` 无词边界（搜 `"WER"` 命中 `660` 条 `"answer"`）与中文复合词分词失效；`8/9` 段 `real_voice/*.wav` 尾部非零硬截断产生耳机尾爆音；`10` 组插图线穿字/框盖点（`fig53` 蓝框盖红点、`fig17/41/131` 线穿字等）；双卷 PDF 因章末 2–3 行参考文献溢出产生 `21` 张 `>65%`（最高 `92.4%`）近全空页；`2026-12.json` 漏存双卡 HA 盈亏平衡分支；以及现有 CI 的 `8` 大门禁盲区。
   - **`P2` 精细打磨项（`26` 项）**：全仓 `18` 处陈旧统计数字、`fig62_en` `"Near-transparent line"` 误译、`fig97_en` `"125 token"` 单复数、`7` 道填空 `hint` 喂饭泄露代码行、`3` 套 CLI 超 `0.6s`、`6` 幅首页 SVG `<10px` 微小字、PDF `>=8` 列宽表 `~6.15 pt` 与 `li` 页顶孤词等。

### 0.2 全仓 `1,223` 项 `git ls-files` 受控资产互斥覆盖总表

| 顶层目录 / 资产分域 | 受控文件数 | 细分资产构成（100% 互斥闭合） | 执行与核验槽位 | Stage A 完成度 |
|---|---:|---|---|---|
| `chapters/` | **25** | `00_overview`、`00a_quickstart`、`00_math`、`01..19`（19 主章）、`20..22`（附录 A/B/C） | `W1-S01..09` + 主线程 + `W3-S02..06, S08, S09` | ✅ **100% (`25/25`)** |
| `chapters_en/` | **25** | 英文版对应 25 篇主教材 Markdown | `W1-S01..09` + 主线程 + `W3-S02..06, S08, S09` | ✅ **100% (`25/25`)** |
| `codes/`（研究手册与说明） | **24** | `8` ZH + `8` EN `HB-00..07` 研究手册（16）+ `codes/{README,README_EN,COVERAGE,THIRD_PARTY}` 与 `research*/README*`、`ch00/README.md`、`fixtures/README.md`（8） | `W1-S10` + 主线程 + `W3-S01, S09` | ✅ **100% (`24/24`)** |
| `codes/`（核/CLI/填空/音频/JSON/锁表） | **447** | `58` `core/*.py` + `44` `__init__.py`（顶层 1 + 章节 23 + `student/` 20）+ `23` 实验 CLI + `20` `student/stubs.py`（承载 `48` 个填空函数）+ `18` `generate_ch*_audio.py` + `112` 合成 WAV + `18` 音频 `MANIFEST.json` + `99` `reports/figure*.json` + `54` 确定性 `fixtures/*` + `1` `SOURCES.lock.json` | `W2-S01..03, S05..07, S10` + `W3-S01, S08, S10` | ✅ **100% (`447/447`)** |
| `figures/` & `figures_en/` | **338** | `169` 中文 PNG + `169` 英文 PNG（`99` 对定量实验图 + `70` 对概念架构图） | `W2-S01..04`（`338/338` `view_file`）+ `W3-S07` 独立复检 | ✅ **100% (`338/338`)** |
| `assets/` | **28** | `6` 双语浏览器实验室 HTML + `2` 实验室 README/导出器 + `6` 首页双语 SVG + `2` 便携导览 HTML + `9` 段 `real_voice/*.wav` + `3` 清单/许可/审计脚本 | `W2-S07` + 主线程 Node/PCM 复核 + `W3-S09` | ✅ **100% (`28/28`)** |
| `site/` & `site_en/` | **98** | 每站 `33` 活页 HTML + `14` 重定向 HTML + `site_search.js` + `search_index.js`（`49 × 2`） | `W2-S08`（DOM + Node 搜索实测）+ `W3-S10` | ✅ **100% (`98/98`)** |
| `dist/` | **2** | `omni-lm-tutorial.pdf`（`1,294` 页）+ `omni-lm-tutorial-en.pdf`（`1,350` 页），共 `2,644` 页 | `W2-S09`（全页扫描 + 24 页栅格目检）+ `W3-S09` | ✅ **100% (`2/2`)** |
| `docs/` | **17** | `16` 份双语/配对专题指南与勘误规范 + `docs/README.md` | `W1-S10` + 主线程 + `W3-S09` | ✅ **100% (`17/17`)** |
| `reports/` | **23** | `13` 份机器可读证据/定量/快照/双语台账 + `10` 份历史审查与施工报告 | 主线程 + `W2-S03, S10` + `W3-S10` | ✅ **100% (`23/23`)** |
| `scripts/` | **102** | `67` 自研构建/绘图/门禁/搜索脚本与模板 + `2` `scripts/README{,_EN}.md` + `33` 离线 `vendor/mathjax-3.2.2` 文件 | `W2-S01..04, S08, S09` + `W3-S09, S10` | ✅ **100% (`102/102`)** |
| `tests/` | **74** | `73` 套 `test_*.py`（`759` 个 `def test_*` 单测）+ `tests/__init__.py` | `W2-S08`（盲区取证）+ `W3-S10`（爆炸半径矩阵） | ✅ **100% (`74/74`)** |
| `.agents/`、`.github/`、`<root>` | **20** | `6` 套 `SKILL.md`、`3` 套 GitHub 工作流、`AGENTS{,_EN}.md`、`README{,_EN}.md`、`THIRD_PARTY_NOTICES{,_EN}.md`、`LICENSE*`（2）、`.gitignore`、`.gitattributes`、`requirements-dev.txt` | `W1-S01, S10` + 主线程 + `W3-S09` | ✅ **100% (`20/20`)** |
| **全仓合计** | **1,223** | **唯一分支 `main` (`58d4189`) 全部受控文件（`0` 遗漏、`0` 盲区）** | **30 路子代理会话 + 主线程一手核验** | ✅ **100.0% (`1,223/1,223`)** |

---

## 1. Wave 1（10/10 既有落盘进度）与主线程一手源码回读核验台账

### 1.1 Wave 1 子代理执行记录（10/10 全部 `COMPLETED`）

| 槽位 | 会话 ID | 角色分工 | 实查文件数 | 状态 | 核心初步发现摘要（已全部经主线程 §1.2 与 Wave 3 交叉裁决） |
|---|---|---|---:|---|---|
| `W1-S01` | `c_f6589f0865312256` | 入口、导读、前哨、第 0 章与第 1 章审计 | `13 / 13` | ✅ 已完成 | `README` 过期 `153` `<audio>` 计数；`00a_quickstart` 页脚误写 `0 figures`；`00_math:462` 残留“前三个核心支柱”；`Ch01:885` 中文误写 VERA “同一底座”；入口至 `Ch01` `1150 ms vs 320 ms` 重复 15+ 次。 |
| `W1-S02` | `c_8ab0134882e45905` | 第 2、3、4 章前端、编解码与多流架构审计 | `6 / 6` | ✅ 已完成 | 54 道练习与双 Householder、Split-RVQ、Gated DeltaNet 算术 100% 闭合；捕获 `Ch02` `80/128-band` (`6.515×/6.525×`)、`BF16/FP16` 微差及 `Ch03` 跨章音频文件名 `ch19_mandarin_4tones_*.wav` 未注记。 |
| `W1-S03` | `c_9204ae4e8e9b07b9` | 第 5 章 ASR/同传/声纹与第 6 章 TTS 流匹配审计 | `4 / 4` | ✅ 已完成 | `Ch05_en:800` (`E05-01`) 十六进制 Unicode 码点手算事故；`Ch06:78` 中英 `<details>` 内外原句逐字重复；`Ch05` 参考文献 #29 `arXiv:2610.35042` 仍用 v1 旧题名 *SimPOTrans*（注：对 `LocalAgreement-2` 表的质疑已在 Wave 3 证伪）。 |
| `W1-S04` | `c_1a193f7793ebe76e` | 第 7 章音频理解推理与第 8 章音乐音视频生成审计 | `4 / 4` | ✅ 已完成 | 捕获 `Ch08` 与 `Ch09` 跨章 ITU-R BT.1359 符号方向反转（注：对 `Ch07` 式 `(7-11)` 正负号的怀疑已由主线程 §1.2 代数验算证伪）。 |
| `W1-S05` | `c_8862ba8b1f8d1b0c` | 第 9 章数据预训练与第 10 章微调音频 RL 审计 | `4 / 4` | ✅ 已完成 | `Ch10 §10.4` 8 种 RL 变体认知过载且漏写 `DAPO/CISPO` $\beta_{\mathrm{KL}}=0$；`Ch10 §10.2` 缺交错 `<|audio_bos|>`/`labels=-100` SFT 掩码表；`Ch10_en:508` `<details>` 首句重复；`ch10:273` 残留 `eq11_7` 键名。 |
| `W1-S06` | `c_64356b3e8e901e25` | 第 11 章全双工对话与第 12 章 Voice Agent 工程审计 | `4 / 4` | ✅ 已完成 | `2026-12.json` 盈亏平衡漏存 `$5,110` 双卡 HA 分支；`latency_simulator.py:423` `"Gilbert-Elliott-style"` 命名失真；`Ch11` 与 `Ch12` 四大主题跨章重复。 |
| `W1-S07` | `c_58210703242eef6d` | 第 13 章流式部署量化与第 14 章客观评测选型审计 | `4 / 4` | ✅ 已完成 | `ch14 E14-15` `try_it` `(+0.81)` vs `0.7619`；跨平台 BLAS 机器精度尾数写死；`Ch13` 缺 `QuaRot/SpinQuant` 与 `KIVI`；`Ch14` 缺 ASR 配对自助法与 MUSHRA 锚点后筛规范。 |
| `W1-S08` | `c_5ab235193dde3a26` | 第 15、16、17 章空间音频、连续扩散与安全水印审计 | `6 / 6` | ✅ 已完成 | `Ch15`、`Ch16` 正文 `0` 个综述 `<details>` 折叠块（注：`Ch17` 经 Wave 2 核实已有 2 个扩展阅读折叠块）；`Ch17 E17-10` 机器精度尾数写死、`E17-04` 5 位小数截断。 |
| `W1-S09` | `c_d1c7f3adf13b75b3` | 第 18、19 章前沿专题与附录 A、B、C 证明审计 | `10 / 10` | ✅ 已完成 | `Ch21:16-18` 速查表章节-练习错绑；`Ch19:193` Willett/Metzger 漏报 WER 与词表；`Ch22 §22.6` 理论峰度 `38.27` 与样本峰度 `34.14` 混用符号 $\kappa$；`Ch19` 缺双轨阅读盒且 `0` 个综述折叠。 |
| `W1-S10` | `c_ca8add557ec515d4` | `HB-00..07`（16 篇）、`docs/`（17 篇）、6 技能与工作流配置审计 | `56 / 56` | ✅ 已完成 | `HB-07` `pipecat-ai==0.0.68` vs 新版 API `P0` 阻断冲突；`docs/learning-path-en.md` 漏译末节；多处文档单测数/播放器数/PDF 页数陈旧漂移。 |

### 1.2 主线程一手源码回读核验与纠偏裁决（Main-Thread Primary Verification）

主线程在宿主 Mac（`HEAD = 58d4189`，`PYTHONPATH=.:.venv/lib/python3.13/site-packages python3` 与 `/opt/homebrew/bin/node v22.22.2`）亲自回读源码并实跑核验，完成 **12 项一手裁决**：

1. **【坐实 · P0】`HB-07` 跨版本依赖与弃用入口**：亲自回读 `codes/chapters/ch00/research{,_en}/07_capstone_voice_agent_and_omni_sft.md:92, 136-156, 330-353`，确认 `L92` 锁 `pipecat-ai[...]==0.0.68`，`L137,144-148,155` 却导入 `0.0.82/0.0.102+` API，`L142-143,351-353` 使用 `1.3.0+` 弃用的 `PipelineRunner`/`PipelineTask`，`L331,343` 未用 `.Settings(...)`（同时主线程核实 `HB-07:351` **已写有** `enable_metrics=True`，修正了 `W3-S01` 对 `HB-07:351` 漏写该参数的次级附带判断；仅 `HB-04:596-605` 需补该提示）。
2. **【证伪排除 · 0 错误】`Ch07` 式 `(7-11)` 与 `clap_infonce_ser.py:737-738`**：式 `(7-11)` $A_{\mathrm{aud}}(s) = \frac{T_a}{T_a + s\exp(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s)}$ 与代码 `np.exp(-np.logaddexp(0.0, np.log(steps) - math.log(n_audio_tokens) + cross_modal_logit_gap + self_echo_drift * steps))` 代数恒等，**排除正负号翻转怀疑**。
3. **【坐实 · P1】`Ch08` vs `Ch09` vs `fig136` ITU-R BT.1359-1 符号方向冲突**：`Ch08:390-404` 宣告全书统一采用官方方向 $\Delta_{\mathrm{AV}} = t_v - t_a \in [-125, +45]\ \mathrm{ms}$，`Ch09:474,720,918` 却改为 $\Delta t = t_a - t_v \in [-45, +125]\ \mathrm{ms}$ 且在表与习题中漏标差值方向（两章 Python 代码核内部转换自洽，冲突纯在正文/图注契约层）。
4. **【坐实 · P1】`Ch05_en:800`（`E05-01`）十六进制码点手算事故**：确认系全仓 33 篇英文文档中唯一一处用裸十六进制码点串规避 CJK 门禁的伪翻译。
5. **【坐实 · P1】`Ch01:885` 中文独有失实表述 `"同一底座"`**：亲自比对 `chapters/01_problem-definition.md:885` 与 `chapters_en/01_problem-definition.md:879`，英文版已无 `"same backbone"`，唯中文版残留 `"同一底座"`。
6. **【坐实 · P1】`Ch10:748,751` 方程差分表漏写 $\beta_{\mathrm{KL}} = 0$ 与 `concept_part3.py:1068` `fig123` `r"$\hat{A}_j + k_3$"` 正负号错误**。
7. **【坐实 · P1】全仓 3 处 `<details>` 内外原句逐字重复**（`Ch06:78` ZH/EN、`Ch10_en:508`）与 **`Ch21:16-18` 速查表错绑 + `verify_appendix_b.py:160-167` 8 卡撞名 12 题**。
8. **【精确分流 · P1】宿主 `arm64` Accelerate vs 云端 `x86_64` OpenBLAS 实跑对比**：分离出真笔误 `ch14 E14-15` `try_it`（`+0.81` vs `0.7619`）与 `ch16 E16-08` `try_it`（`7.89` vs `7.8969` → `7.90`），以及全书 **12 道习题** 硬编码平台相关机器精度尾数（含宿主实跑确认的 `Ch15 E15-03`：`arm64` `9.09e-13 / 8.35e-13` vs `x86_64` `1.36e-12 / 2.76e-12`）。
9. **【坐实 · P1】`real_voice/*.wav` 原始 16-bit PCM 末点跳变**：宿主直接读取波形末点，确认 `8/9` 段在 `sample 38,399` 非零硬截断（`rv_002_80.wav` `x[-1] = -0.16470`）。
10. **【根因查明 · P2】`fig62_en` 与 `fig97_en` 英文图瑕疵**：定位 `scripts/figure_en_translations.json:1793` `"Near-transparent line"`；查明 `scripts/concept_part1.py:1533` 第 ② 列源串 `"Conv1D / Pool ($s=4$)...\n125 token (12.5 Hz)"` 因不含汉字直接绕过翻译表进入 `fig97_en`，导致单数 `125 token` 漏改。
11. **【一手联网补核 · 0 幻觉】**：主线程通过 `google:search` 亲自核实 `arXiv:2609.25611`（*Qwen3.8-Omni: Towards Native Omni-Modal Agents*, 2026-09-22）、`arXiv:2601.23161`（*DIFFA-2*, Findings of ACL 2026 pp. 4789–4805）、`arXiv:2406.06979`（*AudioMarkBench*）、`arXiv:2410.11097` / `arXiv:2507.14988`（*DMOSpeech 1 & 2*）全部真实存在且元数据准确。
12. **【实跑通过】`assets/readme/lab/export-labs.mjs --check`**：`6/6` 双语离线浏览器实验室导出同步校验 `PASS`，且宿主 `tests/test_build_site_and_pdf.py:684` 与 `scripts/exercise_numeric_checks.py:248` 隐式耦合行号 100% 核实。

---

## 2. Wave 2（10/10 满额并发）全资产执行与多模态实证层完成总账

| 槽位 | 会话 ID | 独占审查分域与精确资产边界 | 资产规模 | 状态 |
|---|---|---|---:|---|
| `W2-S01` | `c_c037615e1bfef45c` | 定量图分片 1 多模态逐图目检：`fig00..fig42`（`84/84` PNG）+ `42` 份 `figure*.json` + `quant_style.py` + `make_quant_part1.py` | `84 PNG + 42 JSON` | ✅ 已完成并落盘 |
| `W2-S02` | `c_657c8c101937a5d3` | 定量图分片 2 多模态逐图目检：`fig43..fig82b`（`84/84` PNG）+ `42` 份 `figure*.json` + `make_quant_part2.py` | `84 PNG + 42 JSON` | ✅ 已完成并落盘 |
| `W2-S03` | `c_ebc4881e352d71b7` | 定量尾段与概念图分片 3 多模态逐图目检：`fig83..fig124`（`84/84` PNG）+ 剩余 `15` 份 `figure*.json`（闭合 `99/99`）+ `quant_part{1,2}_data.json` + `concept_part{1,2,3}.py` | `84 PNG + 17 JSON` | ✅ 已完成并落盘 |
| `W2-S04` | `c_d521aeebf95f6f98` | 概念与尾段图分片 4 多模态逐图目检：`fig125..fig167`（`86/86` PNG，闭合 `338/338`）+ `concept_part{3,4,5}.py` + `figure_en_translations.json` + `audit_figure_layout.py` 盲区解剖 | `86 PNG + 6 脚本` | ✅ 已完成并落盘 |
| `W2-S05` | `c_a7bb4beb1af6e309` | 代码核/CLI/习题/填空分片 1（`Ch00–Ch09`）：`21` 核 + `10` CLI + `156` CLI 题 + `25` 填空实跑与 `367` 次模糊/反泄露测试 | `21 核 / 10 CLI / 25 填空` | ✅ 已完成并落盘 |
| `W2-S06` | `c_08a335c99fc0884c` | 代码核/CLI/习题/填空分片 2（`Ch10–Ch19` + `Appendix A–C`）：`37` 核 + `13` CLI + `183` CLI 题 + `23` 填空实跑（闭合 `58` 核/`23` CLI/`48` 填空） | `37 核 / 13 CLI / 23 填空` | ✅ 已完成并落盘 |
| `W2-S07` | `c_dcef60fd2fc72d85` | 音频与交互实验室全检：`18` 套音频脚本（`36` 语种运行 + `6` 套 `--custom-*`）、`121` 段 WAV 波形级淡出/咔嗒/增益审计、`6` 浏览器实验室与 `6` 幅 SVG | `121 WAV + 18 脚本 + 6 Lab + 6 SVG` | ✅ 已完成并落盘 |
| `W2-S08` | `c_5dffd7a4ac970fd6` | 双语静态站（`98` 文件）、离线搜索（25 组中英 Node 实测）、双语 IA 与 `69` 脚本 + `73` `test_*.py`（`759` 单测）门禁盲区取证 | `98 HTML + 69 脚本 + 73 测试` | ✅ 已完成并落盘 |
| `W2-S09` | `c_d7d64d93f37b8b07` | 双卷合订本 PDF（`1,294 + 1,350 = 2,644` 页）：全页版式/CTM/留白/孤行/结构树扫描 + `24` 张高危页栅格化 PNG 多模态目检 + PDF/UA-1 审计 | `2,644 PDF 页 + 24 栅格图` | ✅ 已完成并落盘 |
| `W2-S10` | `c_9e85fc1f9c2a64f8` | 证据台账/榜单/许可/时效重算：`SOURCES.lock.json` (`251` 仓)、`THIRD_PARTY*`、`reports/` `13` 份机器台账（`1,131` 锁、`892` 题名、`2026-12.json` 重算与 9 项 2026-12 外部源核验） | `251 锁仓 + 13 台账` | ✅ 已完成并落盘 |

### 2.1 Wave 2 核心实证战果汇总（全 10 槽关键取证）

1. **`338/338` 双语 PNG 多模态目检 + `99/99` 单图 JSON + `2/2` 聚合 JSON 闭合（`W2-S01..S04`）**：
   - `99/99` 单图 JSON 与 `quant_part1_data.json`（`44`）+ `quant_part2_data.json`（`55`）100% 闭合，`0` `NaN/Inf`，`figure_en_translations.json` `3,468` 词条 `0` 中文泄漏；
   - 捕获 **10 组 `P1` 级图面数学/碰撞/口径缺陷**：`fig123`（`$\hat{A}_j + k_3$` 数学正负号写反）、`fig53(a)`（`61.0 万分/月` 蓝框直接压在红色 `34.7 万` 数据圆点上）、`fig49`（左 `pause_tor_synth` 右 `pause_tor_candor` 未标 `Synth` 致同名模型数值看似矛盾）、`fig08`（VERA 未标系统对且 `54.2/53.6` 紧贴）、`fig17`（帕累托虚线穿过 `BigCodec (80 Hz, 1-cb)`）、`fig41(b)`（`CLAP-FAD = 2.5` 与左下角标切穿两条曲线）、`fig131`（箭头杆穿过 `+X` 且频率轴裸标角度 `φ₁, φ₂`）、`fig150`（VAP 四窗标窗宽 `0.2..0.8s` 易被误读为总长 `0.8s`）、`fig103`（`[16,24,24] · 40 ms` 漏标 `Qwen2.5-Omni` 与 `fig102` `Qwen3-Omni` 混淆）、`fig136`（漏标 `(KAIST 26-01)` / `(ZJU/Kling 26-03)` 且横幅 BT.1359 区间未标方向）；以及 `fig62_en` `"Near-transparent line"` 误译、`fig97_en` `"125 token"` 单复数等 `P2` 打磨项；
   - 查明 **`scripts/audit_figure_layout.py` 几何盲区**：`_check_text_overlaps`（`L735-876`）仅检测 `Text vs Text` 矩形交叠，完全未采样 `Line2D`、`FancyArrowPatch` 与无填充矩形边框折线。
2. **`58/58` `core/*.py` + `23/23` CLI + `48/48` `student/` 填空实跑与对抗模糊测试（`W2-S05, S06`）**：
   - `367` 次越界与对抗输入测试 **`0` 裸 Traceback、`0` Oracle 浮点答案泄露**；
   - 捕获 `ch14 E14-15` `try_it` `+0.81 vs 0.7619`、`ch09 E09-03 --param bands=64` 输出 `"matched_bands_ab_of_16": 36` 及 `main()` 返回 `dict`、`11`（Wave 3 补齐至 `12`）处跨平台 BLAS 机器精度尾数硬编码、`ch12` `latency_simulator.py:422-445` `"Gilbert-Elliott-style"` 命名失真与死变量 `idx`、`ch07/10/17` CLI 超 `0.6s` 预算、以及 `7` 道学生填空 `hint` 泄露完整 NumPy 表达式。
3. **`121/121` WAV 波形级 DSP 审计 + `18/18` 生成器 + `6/6` 浏览器实验室 + `6/6` SVG（`W2-S07`）**：
   - `112/112` 合成 WAV 与 `6/6` `--custom-*` 导出（30 段 WAV + 6 份 HTML）首尾零点干净、`0` 削波、`0` 外链；
   - 捕获 **`assets/audio/real_voice/*.wav` 中 `8/9` 段真人参考切片在 `2.40 s` 处无淡出非零硬截断（`rv_002_80.wav` 末点 `-0.16470` / `-15.7 dBFS` 耳机尾爆音）**、`Ch17:435` `@ 80%` → `@ 80 s` 笔误、`17/18` 套音频脚本缺 `REPO_ROOT` `sys.path` 注入与 `ch02/07` 缺 `--output-dir`、以及首页 `6` 幅 SVG 存在 `8.4–9.8px` 微小文字。
4. **`98/98` 双语静态站 + 离线搜索 Node 实测 + `759` 单测盲区剖析（`W2-S08`）**：
   - 静态 DOM 锚点/公式/滚表 `100%` 干净；查明真实 DOM `<audio>` 精确为 **`162` 个**（修正脚本注释造成的 `228` 朴素正则假象，坐实 `README` `153` 过期）；
   - 捕获 **`site_search.js:179` 裸 `indexOf` 无词边界**（搜 `"WER"` 命中 `660` 条 `"answer"`、`"RL"` `603` 条、`"MOS"` 首屏 `Moshi`）与 **`L111` 纯空白分词**（搜 `"混叠采样"` `0` 条、`"KV-Cache"` 跌 `-88%`、英文站搜中文词条 `0` 条），并定位 7 大 CI 漏检盲区。
5. **`2,644` 页双卷 PDF 全页扫描 + `24` 页栅格化 PNG 目检 + PDF/UA-1 审计（`W2-S09`）**：
   - 字体/书签/`22,182 + 21,336` `/Formula /ActualText` / `169+169` `/Figure /Alt` / `0` 右越界全部满分通过；
   - 捕获 **章末 2–3 行参考文献孤条溢出引发全书 `21` 页（ZH `13` + EN `8`）`>65%` 巨幅留白**（ZH p.960 `92.1%` 空白、EN p.317 `92.4%` 空白、EN p.1182 `90.3%` 空白），以及 `>=8` 列宽表缩至 `~6.15 pt`、`li` 缺 `widows: 3` 页顶单词孤行、`/StructTreeRoot /Link` 缺镜像 `/Alt`。
6. **`251` 锁仓 + `13` 台账重算 + `2026-12` 定价核验（`W2-S10`）**：
   - `251` 仓许可分层与 `1,131` 证据锁 100% 校验通过，9 项 2026 年底模型/API 定价声明外源核实无误；
   - 捕获 `reports/snapshots/2026-12.json` 漏存 `$5,110/月` 双卡 HA 盈亏平衡分支（`346,915 / 609,981 / 1,119,197`）、`claim_readings.json` `rt-cap` 仍为 `pending`、`HB-01:656` `LFSC` 缩写题名及 `2026-12.json` 2 项 TTS 缺 `est_usd_per_call_min`。

---

## 3. Wave 3（10/10 满额并发）跨槽位独立红队证伪与一手文献核验完成总账

| 红队槽位 | 跨分域复用会话 ID | 原 Wave 2 分域 → 现 Wave 3 独立红队分域（100% 异槽交叉反自审） | 状态 |
|---|---|---|---|
| `W3-S01` | `c_9e85fc1f9c2a64f8` | 原台账组 → **16 篇 `HB-00..07` 全部 `pip`/`import`/CLI 跨版本排雷（Pipecat `1.18.0` 精确 API）+ `Kimi-Audio` 协议核查** | ✅ 已完成并落盘 |
| `W3-S02` | `c_d7d64d93f37b8b07` | 原 PDF 组 → **入口、导读、前哨、`Ch00` 与 `Ch01–04` 一手文献（VERA `2509.26542`、TMRoPE、DeltaNet）及流畅度红队** | ✅ 已完成并落盘 |
| `W3-S03` | `c_5dffd7a4ac970fd6` | 原站点组 → **`Ch05–08` 全书 33 篇英文文档十六进制普查、`ITU-R BT.1359-1` 官方标准核对、`<details>` 重复与综述密度红队** | ✅ 已完成并落盘 |
| `W3-S04` | `c_dcef60fd2fc72d85` | 原音频组 → **`Ch09–12` 音频 RL 变体（`DAPO`/`CISPO` $\beta_{\mathrm{KL}}=0$ 与 2026-12 论文）一手核验及 `Ch11↔Ch12` 逐行去重地图** | ✅ 已完成并落盘 |
| `W3-S05` | `c_ebc4881e352d71b7` | 原概念图组 → **`Ch13–14` 现代端侧量化（`QuaRot`/`SpinQuant`/`KIVI`）与评测统计（配对自助法、`ITU-R BS.1534-3`）补全设计** | ✅ 已完成并落盘 |
| `W3-S06` | `c_d521aeebf95f6f98` | 原尾图组 → **`Ch15–19` & 附录 `20–22` 八要素合规（2023 *Nature* Willett/Metzger 精确 WER/词表）、`Ch15/16/19` 折叠行号表与 `Ch21/22` 核定** | ✅ 已完成并落盘 |
| `W3-S07` | `c_a7bb4beb1af6e309` | 原代码 1 组 → **全书 `31+` 幅候选缺陷插图跨槽独立二次 `view_file` 目检、严重度校准与源码坐标补丁表** | ✅ 已完成并落盘 |
| `W3-S08` | `c_c037615e1bfef45c` | 原定量图 1 组 → **全部 `338` 道双语习题最终答案数值穷尽对账、`23` 套 CLI `618` 条 `try_it` 审计与 `48/48` 填空契约/Oracle 注入验证** | ✅ 已完成并落盘 |
| `W3-S09` | `c_657c8c101937a5d3` | 原定量图 2 组 → **全仓 `18` 处陈旧统计数字穷尽定位、6 目标 `style_lint.py` 双语软告警实跑遥测、`17` 篇 `docs/` 与音频/PDF 独立复验** | ✅ 已完成并落盘 |
| `W3-S10` | `c_08a335c99fc0884c` | 原代码 2 组 → **全部 `73` 套 `test_*.py` 施工爆炸半径矩阵、SHA-256 摘要级联失效链与 Stage B 分阶段 10 槽互斥路线图压力测试** | ✅ 已完成并落盘 |

### 3.1 Wave 3 全部 10 路红队核定与主线程交叉补核精要

1. **`W3-S01`（手册与协议）**：核实 `HB-00..06` 依赖（`transformers 5.16.0`、`vllm-omni 0.34.0`、`livekit-agents 1.9.3`、`pipecat-ai 1.18.0`）全部真实有效；深挖出 `HB-07` 除 `L92` `0.0.68` 版本倒挂外，还在 `L142-143, 184, 351-353` 使用了 `1.3.0+` 弃用的 `PipelineTask`/`PipelineRunner`（应迁至 `PipelineWorker`/`WorkerRunner`）并在 `L331, 343` 漏用 `.Settings(...)`（主线程复核确认 `HB-07:351` 已有 `enable_metrics=True`，仅 `HB-04:596-605` 需补该提示）；核实 `MoonshotAI/Kimi-Audio` 衍生自 Qwen2.5 部分为 `Apache-2.0`、其余为 `MIT`，`permissive` 分层合规。
2. **`W3-S02` + 主线程补搜（入口..`Ch04`）**：一手核实 VERA（`arXiv:2509.26542`）原文为 `"GPT-5: 74.8% vs. GPT-realtime: 6.1%"`（异构模型），坐实 `Ch01:885` 中文残留 `"同一底座"` 错误；核实 `Qwen3.8-Omni`（`2609.25611`）、`Qwen3-Omni`（`2509.17765` `[24,20,20] · 80 ms`）、`Qwen2.5-Omni`（HF `config.json` `[16,24,24] · 40 ms`）、`Qwen3.5-Omni`（`2604.15804`）、`Gated DeltaNet`（`2412.06464`）、`Mimi`（`2410.00037`）、`NeuCodec`（`2509.09550`）、`DualCodec`（`2505.13000`）全部准确；坐实 `00_math:462` 中英均残留“前三个核心支柱”。
3. **`W3-S03`（`Ch05–08` 与全英文伪翻译普查）**：核对官方 `ITU-R BT.1359-1 (1998)` PDF（可察觉阈 `+45 ms` 音频超前至 `-125 ms` 音频滞后），确认 `Ch08`/`Ch18` 符合官方符号方向而 `Ch09` 反转未注；扫描全仓 `33` 篇英文文档确认 `Ch05_en:800` 是**唯一**十六进制手算伪翻译（并提醒修复时保持 `test_codes_ch05.py:424` `cer_zh_pct` 契约兼容）；**证伪**对 `Ch05_en:429-437` `LocalAgreement-2` 半截词表的怀疑；核实 `TDT`、`Sortformer`、`SimEvolve`（v1 *SimPOTrans* → v2 *SimEvolve*）、`F5-TTS`、`CosyVoice 3`、`Audio Flamingo 3`、`Step-Audio-R1.5`、`SAM Audio`。
4. **`W3-S04` + 主线程补搜（`Ch09–12` 与 Audio RL）**：一手核实 `DAPO`（`2503.14476`）与 `CISPO`（`2506.13585`）均显式设 $\beta_{\mathrm{KL}} = 0$，坐实 `Ch10:748,751` 方程差分表漏列该核心项；核实 `Dr. GRPO`、`GSPO`、`SAPO`、`Flow-GRPO`、`DiffRO`、`WaveRL`（`2612.18324`）、`Audio-R1`（`2610.34609`）、`Emilia/Emilia2`、`Synchformer`、`DMOSpeech 1/2` 全部真实；给出 `Ch10 §10.4` 折叠手术方案与 `Ch11↔Ch12` 四大主题精确行号 SSOT 去重表。
5. **`W3-S05`（`Ch13–14` 量化与评测补全）**：复算 `Ch13` 全部 Roofline/双账本/9B 显存数值 100% 精确；一手核实 `QuaRot`（`2404.00456`）、`SpinQuant`（`2405.16406`）、`KIVI`（`2402.02750`）、`SmoothQuant`（`2211.10438`）、`AWQ`（`2306.00978`）、`Bisani & Ney (ICASSP 2004)`、`Gillick & Cox (ICASSP 1989)` 与 `ITU-R BS.1534-3 (2015)` MUSHRA 标准，交付可直接落地的 `2×2` Hadamard 消群值手算框、`KIVI` 3 行表、ASR 配对自助法框与 MUSHRA 后筛清单，并定位 `Ch13_en:625`、`Ch14_en:548,707` 11–13 重括号长句。
6. **`W3-S06` + 主线程补搜（`Ch15–22` 八要素与折叠行号）**：查明 2023 *Nature* 双篇一手精确指标——Willett et al.（`PMID:37612500`, `n=1` ALS：`62 WPM`，50 词表 WER **`9.1%`** 发声 / `11.2%` 静默，125k 词表 WER **`23.8%`** 发声 / `24.7%` 静默）与 Metzger et al.（`PMC10826467`, `n=1` 脑干卒中 ECoG 静默：**中位 `78 WPM`**，**`>1,024` 词表中位 WER `25%`**）；新抓获 `verify_appendix_b.py:160-167` `E21-01..08` 与正文 `E21-01..12` 同名错位；**证伪** `Ch15_en` 缺双轨盒（仅 `Ch19` 中英缺双轨盒）；锁定 `Ch15/16/19` 共 12 处文献折叠精确行段。
7. **`W3-S07`（`31+` 幅问题图跨槽独立 `view_file` 复检）**：100% 坐实 10 幅高危图缺陷与代码坐标，新抓获 `fig136` 横幅 BT.1359 未标符号方向，确认 `fig62_en`、`fig97_en`、`fig138_en`、`fig163(a)`、`fig167` 并将 `fig82b_en` 校准为轻微 `P2`。
8. **`W3-S08`（`338` 题全量中英/JSON 对账 + `618` 条 `try_it` + `48` 填空 Oracle 注入）**：
   - **`48/48` `StudentTaskSpec` 契约全绿**：未改桩 `48/48` 干净返回 `INCOMPLETE (rc=1)`、`ref_param_fn` `48/48` 通过、容差统一 `rtol=atol=1e-4`，抽取 `5` 道底层数学公式真注入（`E00-01/04/08, E03-11, E04-16`）`5/5 PASS (rc=0)`；
   - **`618` 条 `try_it_zh/en` 全扫**：除坐实 `ch14 E14-15`（`+0.81` vs `0.7619`，`P1`）外，新捕获 **`ch16 E16-08`**（`chapter16_experiments.py:598-599` 将 `7.8969` 截断写为 `7.89` 而非四舍五入 `7.90`，`P2`），其余 12 条含数值 `try_it` 全部与实跑 JSON 一致；
   - **`338/338` 双语习题最终答案全量对账**：**`0` 处中英实质数值矛盾**；新捕获第 **12** 处跨平台 BLAS 机器精度尾数差异 **`Ch15 E15-03`**（`ZH L915 / EN L920` 写 `9.09e-13 / 8.35e-13`，`arm64` 吻合而 `x86_64` 实跑为 `1.36e-12 / 2.76e-12`）。
9. **`W3-S09`（全仓陈旧数字穷尽定位 + `style_lint` 遥测 + `docs/` 复验）**：精确定位全仓 **`18` 处 `file:line` 陈旧统计数字**；实跑 6 目标 `style_lint.py`（`0` 硬错误，仅 `8` 条软告警：`3` 条 `survey_wall` + `5` 条英文 `long_paren`）；独立复核坐实 `docs/learning-path-en.md` 漏译第 7 节、`8/9` 段 `real_voice` 尾跳变与 PDF 尾注近全空页（同时确认 `docs/errata-2026-12-15.md` 为内联双语无缺译）。
10. **`W3-S10`（`73` 套测试爆炸半径与摘要级联链）**：查明 `figure_dependencies.py` 整文件 SHA-256 级联链（改 `cli_runner.py` 失效 `5` 图、改 `latency_simulator.py` 失效 `3` 图、改 `ch10/ch14` 实验各失效 `1` 图）、`test_build_site_and_pdf.py:684` 对 `.tutorial-bib-list` CSS 的正则硬锁、`exercise_numeric_checks.py:248` 对 `stage2_total_loss_eq11_7` 的隐式绑定、以及 `test_phase2_regressions.py:687-752` 对 `site_search.js` 零 `.innerHTML` / `site_en` 零 CJK 的硬约束。

---

## 4. 全书逐章·逐手册质量记分卡与已证伪假阳性排除台账

### 4.1 全书 `25+25` 主章 + `8+8` 研究手册逐篇审查记分卡

| 篇章 / 编号 | 中英文件 | 技术与算术准确度 | 初学者友好度与详略结构 | 关联插图 / 音频 / 代码核验 | 本轮锁定待修项编号（无则标 `Clean`） |
|---|---|---|---|---|---|
| 入口与治理 | `README*`, `AGENTS*`, `THIRD_PARTY*`, `.agents/*` | ✅ 许可与架构准确 | ⚠️ 统计数字与导语重复 | `6` SVG + `6` Lab `PASS` | `R2-P2-01`, `R2-P2-05`, `R2-P2-15` |
| 导读 `00_overview` | `chapters{,_en}/00_overview.md` | ✅ 路线与选型闭环 | ⚠️ 级联延迟对比略重复 | `fig00, 88, 89` 通过 | `R2-P2-05` |
| 前哨 `00a_quickstart` | `chapters{,_en}/00a_quickstart.md` | ⚠️ 页脚配图数自相矛盾 | ✅ 15 分钟三实验极佳 | `fig165` 通过 | `R2-P1-08` |
| 第 0 章 `00_math` | `chapters{,_en}/00_math-foundations.md` | ⚠️ `L462` 残留“前三个支柱” | ✅ 148 KB 六支柱推导扎实 | `ch00` 核/填空 `PASS` | `R2-P1-03` |
| 第 1 章 `Ch01` | `chapters{,_en}/01_problem-definition.md` | ⚠️ `L885` ZH 误写 VERA “同一底座” | ✅ 范式演进清晰 | `fig02, 06, 08` 待微调 | `R2-P1-02`, `R2-P2-05`, `R2-P2-18` |
| 第 2 章 `Ch02` | `chapters{,_en}/02_acoustic-frontends-ssl.md` | ✅ 算术全闭合（1 处 BLAS 尾数） | ✅ 直观清晰（EN 1 处长括号） | `fig14` 措辞；`ch02` 缺 `--output-dir` | `R2-P1-12`, `R2-P2-06`, `R2-P2-09`, `R2-P2-14`, `R2-P2-18` |
| 第 3 章 `Ch03` | `chapters{,_en}/03_discrete-audio-tokenizers.md` | ✅ Split-RVQ/FSQ 精确（1 处尾数） | ✅ 试听对比直观 | **`fig17` 线穿字**；`real_voice` 尾爆音 | `R2-P1-12`, `R2-P1-19`, `R2-P1-20`, `R2-P2-06`, `R2-P2-11`, `R2-P2-18` |
| 第 4 章 `Ch04` | `chapters{,_en}/04_multimodal-architectures.md` | ✅ TMRoPE / DeltaNet / `Qwen3.8` 核实 | ✅ 架构主线稳健 | **`fig103` 漏标 `Qwen2.5-Omni`**；`fig97_en` | `R2-P1-21`, `R2-P2-11`, `R2-P2-17` |
| 第 5 章 `Ch05` | `chapters{,_en}/05_asr-translation-speaker.md` | ❌ **`Ch05_en:800` 十六进制手算 CER** | ⚠️ 172 KB 综述密度偏高 | `fig30, 32` 徽章；`SimEvolve` v2 题名 | `R2-P1-01`, `R2-P2-03`, `R2-P2-18` |
| 第 6 章 `Ch06` | `chapters{,_en}/06_tts-speech-generation.md` | ⚠️ `L78` 中英 `<details>` 原句重复 | ✅ 流匹配推导通透 | `fig35` 徽章；`real_voice` 响度差 | `R2-P1-07`, `R2-P1-12`, `R2-P1-19`, `R2-P2-14`, `R2-P2-18` |
| 第 7 章 `Ch07` | `chapters{,_en}/07_audio-understanding-reasoning.md` | ✅ 式 `(7-11)` 证伪无误 | ✅ CoT 衰减机理清晰 | `fig40`；`ch07` CLI `0.68s` & 缺 `--output-dir` | `R2-P2-11`, `R2-P2-12`, `R2-P2-14`, `R2-P2-18` |
| 第 8 章 `Ch08` | `chapters{,_en}/08_music-sfx-av-generation.md` | ⚠️ 与 `Ch09` BT.1359 符号承诺冲突 | ✅ 音乐/AV 生成清晰 | **`fig41(b)` 线穿字**；1 处 BLAS 尾数 | `R2-P1-04`, `R2-P1-12`, `R2-P1-20`, `R2-P2-11` |
| 第 9 章 `Ch09` | `chapters{,_en}/09_data-engineering-and-multimodal-pretraining.md` | ⚠️ BT.1359 反转未注；`ch09` 键名硬编码 | ✅ Emilia/去重管线扎实 | `ch09` `matched_bands_ab_of_16` & `main()` | `R2-P1-04`, `R2-P1-11`, `R2-P2-11`, `R2-P2-13` |
| 第 10 章 `Ch10` | `chapters{,_en}/10_sft-preference-and-audio-rl.md` | ❌ **表漏 `DAPO/CISPO` $\beta_{\mathrm{KL}}=0$；`fig123` `+k_3` 错** | ⚠️ `§10.4` 8 变体过载；`EN:508` 重复 | **`fig123` 数学错**；`ch10` CLI `0.78s` & `eq11_7` | `R2-P1-05`, `R2-P1-06`, `R2-P1-07`, `R2-P1-16`, `R2-P2-04`, `R2-P2-12`, `R2-P2-13`, `R2-P2-19` |
| 第 11 章 `Ch11` | `chapters{,_en}/11_full-duplex-dialogue.md` | ✅ 双工状态机准确（1 处尾数） | ⚠️ 与 `Ch12` AEC/瀑布部分重复 | **`fig49` 漏标 `Synth`**；**`fig150` 窗宽歧义** | `R2-P1-12`, `R2-P1-16`, `R2-P1-20`, `R2-P1-21`, `R2-P2-18`, `R2-P2-19` |
| 第 12 章 `Ch12` | `chapters{,_en}/12_voice-agent-engineering.md` | ⚠️ `latency_simulator` GE 命名失真 | ⚠️ 与 `Ch11` 幻影回滚部分重复 | **`fig53(a)` 蓝框盖红点**；`2026-12.json` 漏 HA | `R2-P1-13`, `R2-P1-16`, `R2-P1-20`, `R2-P1-23` |
| 第 13 章 `Ch13` | `chapters{,_en}/13_streaming-serving-edge.md` | ⚠️ **缺 `QuaRot/SpinQuant` 与 `KIVI`** | ⚠️ `EN:625` 12 对括号（1 处尾数） | `fig59, 61, 62_en`（`"Near-transparent"`） | `R2-P1-12`, `R2-P1-14`, `R2-P2-09`, `R2-P2-16`, `R2-P2-18` |
| 第 14 章 `Ch14` | `chapters{,_en}/14_evaluation-benchmarks-selection.md` | ⚠️ **缺 ASR 配对自助法 & MUSHRA 后筛；`E14-15` `+0.81` 错** | ⚠️ `EN:548,707` 11–13 对括号 | `fig64_en, 66, 69` 微调；2 处 BLAS 尾数 | `R2-P1-10`, `R2-P1-12`, `R2-P1-15`, `R2-P2-09`, `R2-P2-18` |
| 第 15 章 `Ch15` | `chapters{,_en}/15_spatial-array-enhancement-bridge.md` | ✅ 阵列/WPE 精确（2 处 BLAS 尾数） | ⚠️ **`0` 个综述折叠（`L564` 软告警）** | **`fig131` 箭头穿 `+X` & 频率轴标角度** | `R2-P1-12`, `R2-P1-16`, `R2-P1-21`, `R2-P2-11` |
| 第 16 章 `Ch16` | `chapters{,_en}/16_continuous-and-diffusion-audio-lm.md` | ✅ 扩散/FSQ 精确（`E16-08` `7.89` 截断） | ⚠️ **`0` 个综述折叠（4 处文献段）** | `fig75, 167` 微调；1 处 BLAS 尾数 | `R2-P1-12`, `R2-P1-16`, `R2-P2-10`, `R2-P2-11`, `R2-P2-18`, `R2-P2-19` |
| 第 17 章 `Ch17` | `chapters{,_en}/17_safety-watermarking-privacy.md` | ⚠️ `L435` `@ 80%` 笔误；1 处尾数 | ✅ 已有 2 处扩展阅读折叠 | `fig77, 163(a)`；`ch17` CLI `0.76s` | `R2-P1-12`, `R2-P2-07`, `R2-P2-10`, `R2-P2-12`, `R2-P2-18`, `R2-P2-19` |
| 第 18 章 `Ch18` | `chapters{,_en}/18_embodied-av-avatars-gui-agents.md` | ✅ 双篇 Avatar Forcing 正文消歧清晰 | ✅ 具身与 GUI 停止预算极佳 | **`fig136` 漏标机构年月与 BT.1359 方向** | `R2-P1-04`, `R2-P1-21` |
| 第 19 章 `Ch19` | `chapters{,_en}/19_clinical-neuro-and-scientific-acoustics.md` | ❌ **`L193` *Nature* BCI 漏报 WER/词表 (`P0`)** | ⚠️ **缺双轨阅读盒 + `0` 个综述折叠** | `fig82b_en, 138_en` 微调 | `R2-P0-02`, `R2-P1-16`, `R2-P2-09`, `R2-P2-17`, `R2-P2-18` |
| 附录 A `Ch20` | `chapters{,_en}/20_appendix-symbols-math.md` | ✅ `N1–N9` 符号规则 100% 闭合 | ✅ 速查清晰 | `fig140` 微调 | `R2-P2-19` |
| 附录 B `Ch21` | `chapters{,_en}/21_appendix-guide.md` | ❌ **`L16-18` 速查表错绑 + CLI 8 卡撞名 12 题** | ✅ 24 行排障树实用度极高 | `cascade_triage.py:512` `e20_08_` | `R2-P1-08`, `R2-P1-09`, `R2-P2-13` |
| 附录 C `Ch22` | `chapters{,_en}/22_appendix-advanced-math.md` | ✅ 证明全绿（`38.27/34.14` 宜加角标） | ✅ 证明严谨（`EN:175` 长括号） | PDF 式 `(22-2)` 编号间距偏紧 | `R2-P2-08`, `R2-P2-09`, `R2-P2-25` |
| 手册 `HB-00..06` | `codes/chapters/ch00/research{,_en}/00..06_*.md` | ✅ 依赖版本线上真实有效 | ✅ 工程复现路径清晰 | `HB-01:656` 缩写题名；`HB-04` 2 项微调 | `R2-P2-03`, `R2-P2-22` |
| 手册 `HB-07` | `codes/chapters/ch00/research{,_en}/07_*.md` | ❌ **`pipecat==0.0.68` + 弃用 `PipelineRunner` (`P0`)** | ✅ 端到端架构设计优秀 | 必做版本与 `1.18.0` API 同步修复 | **`R2-P0-01`** |
| 配套 `docs/` | `docs/*.md`（17 篇） | ⚠️ **`learning-path-en.md` 漏译第 7 节** | ⚠️ 学习路径四站偏电报式 | 5 处旧单测/PDF 页数待同步 | `R2-P1-17`, `R2-P2-01` |

### 4.2 本轮严谨证伪并排除的 `7` 项假阳性怀疑（严禁 Stage B 误改）

| 序号 | 曾被怀疑的线索 | 一手证伪依据与核定结论 |
|---:|---|---|
| 1 | `Ch07` 式 `(7-11)` 与 `clap_infonce_ser.py:737` 指数正负号相反 | 主线程代数推导验证 $\exp(-\operatorname{logaddexp}(0, \ln(s/T_a)+\Delta_{\mathrm{mod}}+\lambda_{\mathrm{echo}}s)) \equiv \frac{T_a}{T_a + s\exp(\Delta_{\mathrm{mod}}+\lambda_{\mathrm{echo}}s)}$，**100% 恒等无误**。 |
| 2 | `Ch05_en:429-437` `LocalAgreement-2` 表 `"today t"` / `"today the wea"` 为排版截断 bug | `W3-S03` 回读上下文确认 `L437` 专门剖析字符级最长公共前缀（LCP）切碎半截英文单词的病灶，属**刻意教学正反例**。 |
| 3 | `Ch17` 正文 `0` 个扩展阅读 `<details>` 综述折叠块 | `W2-S08` DOM/源码核查确认 `Ch17` 已有 **`2` 个** `📚` 扩展阅读折叠块；真正为 `0` 的是 `Ch15`、`Ch16`、`Ch19`。 |
| 4 | `Ch15_en` 缺失章首双轨阅读路线盒（中英不对称） | `W3-S06` 回读 `chapters_en/15_spatial-array-enhancement-bridge.md:15` 确认中英均已有双轨盒；真正缺失双轨盒的是 **`Ch19`（中英双版）**。 |
| 5 | 全站存在 `228` 个 `<audio>` 播放器 | `W2-S08` 剥离 `<script>` 后确认每页底部互斥脚本注释含 2 个字面 `<audio>` 字符串（`33×2=66`），**真实 DOM `<audio>` 元素精确为 `162` 个**。 |
| 6 | `docs/errata-2026-12-15.md` 缺英文配对文档 | `W3-S09` 全文核查确认该表第 3 列为中文、第 4 列 `Check or scope` 为英文，属**单文件内联双语表**。 |
| 7 | `fig16/17` Mimi PESQ `2.26` 与正文表 3-1 `2.25` 未解释矛盾 / `fig142` `\Lambda` 大小写错 | `W2-S01` 核实 `Ch03:534` 已显式说明 `2.26` 引自 SAC 表 1、`2.25` 引自 Llasa 表 1；`W2-S04` 核实 `fig142` 大写 $\Lambda$ 与附录定义一致。 |

---

## 5. 全书分级问题与改进总账（Master `P0` / `P1` / `P2` Defect & Improvement Catalog）

> **字段完备性说明**：以下全部 **`52` 项**（`2` `P0` + `24` `P1` + `26` `P2`）逐一列明：**唯一编号、类别、精确文件行号/资产定位、原文摘录或实测值、一手依据与 URL、置信度（`High`/`Medium`/`待核实`）、初学者影响、以及改造粒度（`Small Fix` vs `Major Restructure`）**。

### 5.1 `P0` 阻断级代码运行硬伤与核心学术合规红线（2 项）

#### `R2-P0-01` — 【过时/错误 · 代码运行阻断】压轴实战手册 `HB-07`（中英）锁定 `pipecat-ai==0.0.68` 却混用 `0.0.102+` 导入路径与 `>=1.3.0` 已弃用执行器
- **精确位置**：`codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md:92, 137-156, 184, 331-353`；`codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md:92, 137-156, 184, 331-353`（对比 `04_serving_edge_and_voice_agents.md:68, 556` 已锁 `1.18.0`）。
- **原文摘录**：
  - `L92`：`uv pip install "pipecat-ai[daily,silero,local-smart-turn-v3,deepgram,openai,cartesia]==0.0.68"`
  - `L137, 142-148, 155`：`from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3`、`from pipecat.pipeline.runner import PipelineRunner`、`from pipecat.pipeline.task import PipelineParams, PipelineTask`、`from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair`、`from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy`
  - `L331, 343, 351-353`：直接向 `OpenAILLMService(...)`/`CartesiaTTSService(...)` 传裸构造参数并用 `await PipelineRunner().run(task)` 启动。
- **一手依据与 URL**：
  - PyPI `pipecat-ai 1.18.0`（2026-12-04 发布）：https://pypi.org/project/pipecat-ai/
  - Pipecat Flows / Aggregator 演进（`LLMContext`/`LLMContextAggregatorPair` 于 `0.0.82` 方引入）：https://github.com/pipecat-ai/pipecat-flows/releases
  - Smart Turn V3 官方文档（`LocalSmartTurnAnalyzerV3` 于 `0.0.102` 内置，无需 `local-smart-turn-v3` extra）：https://docs.pipecat.ai/api-reference/server/utilities/turn-detection/smart-turn-overview
  - Pipecat `1.3.0+` `PipelineWorker` / `WorkerRunner` 官方迁移指南：https://docs.pipecat.ai/pipecat/learn/your-first-agent
- **置信度**：`High`（主线程源码逐行核实 + 官方文档与 `HB-04` 交叉印证）。
- **对初学者影响**：全书收官综合项目第 1 步 `uv pip install` 与 `python voice_agent.py` 100% 报错退出（`ImportError` / extra 不存在），直接阻断实战闭环。
- **改造方案（`Small Fix`）**：中英双版同步：① `L92` 升级为 `uv pip install "pipecat-ai[daily,silero,deepgram,openai,cartesia]==1.18.0"`；② `L142-143, 184, 351-353` 迁移至 `PipelineWorker` + `WorkerRunner`（或与 `HB-04` 完全一致的 `1.18.0` 可运行入口），`L331, 343` 对齐 `1.18.0` `.Settings(...)` 参数风格。

#### `R2-P0-02` — 【缺失/不准 · 八要素合规红线】`Ch19` 引用 2023 *Nature* 双篇脑机语音里程碑仅报语速（`62 / 78 WPM`），漏报词错率 WER、词表规模、发声/静默模式与 `n=1` 受试者
- **精确位置**：`chapters/19_clinical-neuro-and-scientific-acoustics.md:193`；`chapters_en/19_clinical-neuro-and-scientific-acoustics.md:190`。
- **原文摘录**：`Willett 等（Nature 620, 1031–1036, 2023）基于皮层内微电极阵列在肌萎缩侧索硬化受试者上实现 62 词/分的语音脑机接口解码；Metzger 等（Nature 620, 1037–1046, 2023）利用高密度皮层脑电图（ECoG）同步驱动文本、语音合成与面部虚拟人达到 78 词/分`
- **一手依据与 URL**：
  - Willett et al., *Nature* **620**, 1031–1036 (2023), `doi:10.1038/s41586-023-06377-x`（https://pubmed.ncbi.nlm.nih.gov/37612500/ ）：单名 ALS 受试者 T12（`n=1`），`62 WPM`，**50 词表 WER `9.1%`**（发声尝试；静默 `11.2%`），**125,000 词表 WER `23.8%`**（发声尝试；静默 `24.7%`）。
  - Metzger et al., *Nature* **620**, 1037–1046 (2023), `doi:10.1038/s41586-023-06443-4`（https://pmc.ncbi.nlm.nih.gov/articles/PMC10826467/ ）：单名脑干卒中严重构音障碍受试者（`n=1`，253 通道高密度 ECoG，静默尝试发声），**中位 `78 WPM`**，**`>1,024` 词表中位 WER `25%`**。
- **置信度**：`High`（PubMed / PMC 一手摘要与正文核实）。
- **对初学者影响**：违反 `AGENTS.md §3` 定量对比八要素规范；初学者只看到接近日常语速一半的 `62/78 WPM`，却不知大词表仍有 `~24%–25%` 词错率且系 `n=1` 侵入式临床个案，易严重高估侵入式语音 BCI 成熟度。
- **改造方案（`Small Fix`）**：在中英 `Ch19:193` / `EN:190` 补齐精确词表、WER、发声/静默模式与 `n=1` 限定，并运行 `relocate_evidence_lines.py` 刷新行锁。

---

### 5.2 `P1` 实质性技术·教学·视觉·搜索·排版缺陷与核心拼图缺失（24 项）

| 编号 | 类别 | 精确资产位置 (`file:line`) | 原文摘录 / 实测证据 | 一手依据与 URL | 置信度 | 初学者影响 | 改造粒度与精确规格 |
|---|---|---|---|---|---|---|---|
| **`R2-P1-01`** | 初学者表达晦涩 / 伪翻译事故 | `chapters_en/05_asr-translation-speaker.md:800` (`E05-01` EN) | `"Unicode code points in hex: 4ECA 5929 4E0B 5348 4E09 70B9 5F00 4F1A ... replace character 5 with 56DB ... end in 3002"` | 本仓 `chapters/05_*.md:811` & `codes/chapters/ch05/chapter05_experiments.py:75` (`cer_zh_pct=25.0`) | `High` | 英文读者被迫像十六进制调试器一样对比 UTF-16 码点算 CER，丧失自然语言字符直觉 | **`Small Fix`**：在英文题面改用罗马化音节/8 字符槽位对齐展示（如 `jin-tian-xia-wu-san-dian-kai-hui.` → `...-si-...-hui[2]` 逐槽标 `C1..C8` 并注对应普通话 8 字句），不动 `chapter05_experiments.py` 的 `cer_zh_pct` 数值以保 `test_codes_ch05.py:424` 100% 兼容 |
| **`R2-P1-02`** | 不准 / 归因过度外推 | `chapters/01_problem-definition.md:885, 445, 456` + `scripts/make_quant_part1.py:875` (`fig08(a)`) | ZH `L885`：`"同一底座在纯文本条件下准确率为 74.8%，切换为端到端原生语音后跌至 6.1%"`（EN `L879` 已删去同一底座）；`fig08(a)` 仅标 `"VERA 竞赛数学"` 未标模型名 | VERA 原文 `arXiv:2509.26542`（https://arxiv.org/html/2509.26542v1 ）：`"GPT-5: 74.8% vs. GPT-realtime: 6.1%"`（异构模型对比） | `High` | 误导读者以为 `74.8% → 6.1%` 是同一权重底座开关语音模态的受控消融 | **`Small Fix`**：删去 `Ch01:885` `"同一底座"` 改为 `"纯文本旗舰模型 GPT-5（74.8%）与端到端原生语音模型 GPT-realtime（6.1%）"`，并在 `Ch01:445,456` 与 `fig08(a)` 补标 `GPT-5 vs. GPT-realtime` |
| **`R2-P1-03`** | 过时 / 章节自指失配 | `chapters/00_math-foundations.md:462`；`chapters_en/00_math-foundations.md:462` | ZH：`"本章覆盖前三个核心支柱（§0.2.1 至 §0.2.3）"`；EN：`"covers the first three pillars (§0.2.1–§0.2.3)"` | 本章目录实际含 **6 大支柱 `§0.2.1–§0.2.6`**（含流匹配 ODE、最优传输与梯度方差） | `High` | 初学者读到半途误以为后三节不属于第 0 章主干或系拼接残片 | **`Small Fix`**：中英同步改为 `"本章覆盖全部六个核心数学支柱（§0.2.1 至 §0.2.6）"` |
| **`R2-P1-04`** | 跨章符号冲突 | `chapters/08_*.md:390-404` vs `chapters{,_en}/09_*.md:474,720,918` (EN `470,710,908`) vs `scripts/concept_part4.py:1090` (`fig136`) | `Ch08:390` 宣告 `"全书采用统一符号约定：Δ_AV = t_v - t_a ∈ [-125, +45] ms"`，`Ch09` 却写 `Δt = t_a - t_v ∈ [-45, +125] ms`（表与题写裸 `[-45, +125] ms`），`fig136` 又印裸 `[-125, +45] ms` | 官方 `ITU-R BT.1359-1 (1998)` PDF（https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1359-1-199811-I!!PDF-E.pdf ）：`+45 ms` 音频超前，`-125 ms` 音频滞后 | `High` | 连续读第 8、9、18 章时上下界正负号来回翻转，极易在数据清洗过滤器里写反阈值 | **`Small Fix`**：在 `Ch09` 正文/表格/习题与 `fig136` 横幅显式标明差值定义（如 `τ_lag = t_a - t_v ∈ [-45, +125] ms（等价于第 8 章官方约定 Δ_AV = t_v - t_a ∈ [-125, +45] ms）`），保持 `ch08/ch09` Python 代码核输出键不变 |
| **`R2-P1-05`** | 缺失 / 算法公式不完整 | `chapters/10_sft-preference-and-audio-rl.md:748, 751`；`chapters_en/10_*.md:728, 731` | 表头称 `"相对 GRPO 式 (10-14) 的精准修改项"`，式 `(10-14)` 含 $-\beta_{\mathrm{KL}}\widehat{D}_{\mathrm{KL}}^{(k_3)}$，但 `DAPO` 与 `CISPO` 行均漏写移除 KL 惩罚（$\beta_{\mathrm{KL}}=0$） | `DAPO` `arXiv:2503.14476`（https://arxiv.org/pdf/2503.14476 ）；`CISPO` `arXiv:2506.13585`（https://arxiv.org/html/2506.13585v1 ：*"There is no KL penalty term in CISPO"*） | `High` | 读者按差分表复现 DAPO/CISPO 时会保留 $\beta_{\mathrm{KL}} > 0$，把策略拉回 SFT 抑制长链音频推理增益 | **`Small Fix`**：在中英 `DAPO` 与 `CISPO` 两行明确加上 `+ 移除 KL 惩罚项（β_KL = 0）` |
| **`R2-P1-06`** | 错误 / 图面数学符号写反 | `scripts/concept_part3.py:1068` → `figures{,_en}/fig123_concept_audio_rl_taxonomy.png` | GRPO 组归一化模块框打印 `r"$\hat{A}_j + k_3$"` | Schulman 无偏近似 $k_3 = (r-1)-\ln r \ge 0$，GRPO 目标是**减去** $-\beta k_3$（`Ch10` 式 `10-14`） | `High` | 把非负 KL 散度画成加号 `+ k_3`，直接误导初学者以为偏离参考模型越远奖励越高 | **`Small Fix`**：修改 `concept_part3.py:1068` 为 `r"$\hat{A}_j,\; -\beta k_3$"`（同步检查 `figure_en_translations.json`）并重绘 `fig123` 中英 PNG |
| **`R2-P1-07`** | 冗余 / 编辑拼接重影 | `chapters/06_tts-speech-generation.md:78`；`chapters_en/06_*.md:78`；`chapters_en/10_*.md:508` | 全仓唯一 3 处 `<details>` 折叠块展开后首句与折叠块外紧邻段原句逐字重复（`Pure Codec AR...` 与 `Anchored by Eqs. (10-13)–(10-14)...`） | 主线程全仓 66 篇 Markdown 邻近前缀精确扫描坐实 | `High` | 读者点开折叠块立刻读到与上一行一模一样的句子，破坏教材编辑质感 | **`Small Fix`**：删去 3 处 `<details>` 内部重复的引导首句，仅保留折叠块内的增量模型谱系 |
| **`R2-P1-08`** | 错误 / 章节导览与页脚错配 | `chapters{,_en}/21_appendix-guide.md:16-18` (EN `18-20`)；`chapters{,_en}/00a_quickstart.md:369` | `Ch21` 速查表写 `§21.2 → E21-01..04`、`§21.3 → E21-05..08`（实则 12 题全在 `§21.4`）；`00a` 正文 `L95` 嵌 `fig165` 但页脚写 `0 figures / 配图 0 张` | 主线程与 `W2-S04`/`W3-S06` 源码核实 | `High` | 读者按速查表跳转扑空；前哨页脚自相矛盾 | **`Small Fix`**：`Ch21` 速查表 `§21.2` 标 `—`、`§21.3` 标 `24 条故障排障卡`、`§21.4` 标 `E21-01～E21-12`；`00a` 页脚更正为 `1 figure / 配图 1 张` |
| **`R2-P1-09`** | 错误 / CLI 与正文题号撞名错位 | `codes/chapters/appendix_b/verify_appendix_b.py:160-167` vs `chapters{,_en}/21_appendix-guide.md:348, 363-759` | 正文有 `12` 道习题 `E21-01..12`，CLI 仅有 `8` 个同名 ID `E21-01..08`（前 8 题两两合并），跑 `--exercise E21-04` 实际执行正文 `E21-07/08`（GRPO 奖励黑客）而非正文 `E21-04`（声码器 Hann OLA） | 主线程回读 `verify_appendix_b.py:159-168` 坐实 | `High` | 初学者复制正文题号跑 CLI 得到完全错位的技术层与数值，极度困惑 | **`Small Fix`**：在 `verify_appendix_b.py` 增加章节题号精确路由（或引入 `C21-01..08` 卡片 ID + 支持 `--chapter-exercise E21-01..12` 映射并在输出中回显对应正文题号），保持既有单测向后兼容 |
| **`R2-P1-10`** | 错误 / CLI 提示数值笔误 | `codes/chapters/ch14/chapter14_experiments.py:772-773` (`E14-15`) | `try_it_zh/en` 写 `"对比全集 Spearman (+0.81) 与前 4 名近真人子集 UTMOS 秩反转 (-1.00)"`，实跑 `full_utmos_spearman = 0.7619` | 主线程、`W2-S06`、`W3-S08` 三方实跑核实 | `High` | 学生运行 `--exercise E14-15` 看到 `0.7619` 与紧邻 `Try it` 提示 `+0.81` 不符，怀疑自己环境出错 | **`Small Fix`**：将 `+0.81` 修正为 `+0.7619`（注意：`W3-S10` 查明改此文件会级联刷新 `fig160` 的 `generator_inputs` SHA-256，须在 Phase B3 重跑 `make_quant_part2.py`） |
| **`R2-P1-11`** | 错误 / 参数化键名写死与返回类型违约 | `codes/chapters/ch09/chapter09_experiments.py:265, 1106` (+ `student/__init__.py:114`) | 跑 `E09-03 --param bands=64 --json` 输出自相矛盾的 `"matched_bands_ab_of_16": 36`；`E09-02` 改阈值仍叫 `*_tau30`；`L1106` `main()` 返回 `dict` 而非 `int` `0` | `W2-S05` 242 组 `--param` 实跑捕获 + `W3-S10` 耦合核实 | `High` | 鼓励读者动手改参实验时输出“16 带中匹配 36 带”的荒谬键名，且 `sys.exit(main())` 会把字典当非零退出码 | **`Small Fix`**：`main()` 统一返回 `0`；新增语义无硬编码的新键（如 `matched_bands_ab`、`n_bands`，保留默认 `bands=16` 时兼容别名或同步更新 `ch09/student/__init__.py:114`） |
| **`R2-P1-12`** | 不准 / 跨平台浮点尾数过度精确写死 | 全书 **12 道习题** 中英正文：`Ch02 E02-03`、`Ch03 E03-14`、`Ch06 E06-17`、`Ch08 E08-14`、`Ch11 E11-17`、`Ch13 E13-17`、`Ch14 E14-14`、`Ch14 E14-16`、`Ch15 E15-03`、`Ch15 E15-11`、`Ch16 E16-14`、`Ch17 E17-10` | 正文按 macOS `arm64` Accelerate 将机器零残差写死到 3 位有效数字（如 `E14-14` `1.18e-14`、`E15-03` `9.09e-13`），Linux `x86_64` OpenBLAS 实跑为 `7.11e-15`、`1.36e-12` | 主线程（macOS `arm64`）与 `W2-S05/06`/`W3-S08`（Linux `x86_64`）双平台实跑交叉验证 | `High` | 在 Linux / Windows / Colab 上跟着敲命令的初学者发现尾数对不上，误以为复现失败 | **`Small Fix`**：将 12 处机器零残差统一表述为平台无关量级上界（如 `< 10^{-11}` 或 `\sim 10^{-15}（双精度机器零量级，具体尾数随 BLAS 平台微变）`） |
| **`R2-P1-13`** | 不准 / 算法命名失真与死代码 | `codes/chapters/ch12/core/latency_simulator.py:422-445` & `chapters{,_en}/12_voice-agent-engineering.md` | `_generate_loss_mask` 称 `"Deterministic Gilbert-Elliott-style bursty packet loss mask"`，实为随机位置塞入长度 `1/2` 固定簇（非二态马尔可夫链），且 `L433,438` 含死变量 `idx` | `W2-S06` 代码审计 + `W3-S10` 级联核实（关联 `fig50, 52, 53` 摘要） | `High` | 混淆固定丢包配额掩码与真实 Gilbert-Elliott 二态马尔可夫转移概率 $P(G\to B)=p, P(B\to G)=r$ | **`Small Fix`**：将函数文档与正文精确表述为“固定丢包率配额下的确定性突发簇掩码（教学简化版 Gilbert-Elliott 突发近似）”并补注二态稳态公式 $\pi_B = p/(p+r)$，清理死变量 `idx`，随后刷新 `fig50/52/53` 摘要 |
| **`R2-P1-14`** | 缺失 / 端侧部署核心拼图空白 | `chapters{,_en}/13_streaming-serving-edge.md` (`§13.3`, `L329-485`) | 附录 `Ch22 §22.6.4` 推导了 `SmoothQuant`，但主章 `Ch13` 全章 `0` 次讲解 `SmoothQuant`、正交旋转消群值（`QuaRot`/`SpinQuant`）与 `KIVI` 非对称 KV Cache 量化 | `QuaRot` `arXiv:2404.00456`；`SpinQuant` `arXiv:2405.16406`；`KIVI` `arXiv:2402.02750`；`AWQ` `arXiv:2306.00978` | `High` | 初学者学完端侧部署章却不知现代 4-bit LLM 与 2-bit KV Cache 靠什么压制激活离群通道 | **`Small Fix`（约 30 行高含金量补丁）**：在 `Ch13 §13.3` 增补正交旋转消群值小节（含 `W3-S05` 设计的 `2×2` Hadamard 旋转 `[8,0]^T → [5.66,5.66]^T` 峰值降 `-29.3%` 手算框 + `KIVI` Key 按通道 / Value 按 token 3 行对照表，并回链 `Ch22 §22.6.4`） |
| **`R2-P1-15`** | 缺失 / 评测统计与主观听测标准空白 | `chapters{,_en}/14_evaluation-benchmarks-selection.md` (`§14.2`, `§14.3`) | 有 Arena Elo 自助法，但缺 ASR 词错率句级配对显著性检验（Paired Bootstrap / MAPSSWE），且提 MUSHRA 却未给 `3.5/7 kHz` 低通锚点与 `<90` 听众后筛红线 | Bisani & Ney (ICASSP 2004, `doi:10.1109/ICASSP.2004.1326009`)；Gillick & Cox (ICASSP 1989)；官方 `ITU-R BS.1534-3 (2015)` PDF | `High` | 读者做 ASR 消融易把 `0.2 pp` 统计噪声当 SOTA 提升，做编解码 MUSHRA 易漏设锚点与后筛 | **`Small Fix`（两处各 ~15 行规范框）**：在 `§14.2` 增补 `ITU-R BS.1534-3` 隐藏参考 + `3.5/7 kHz` 双锚点 + `>15%` 样本隐藏参考 `<90` 剔除清单；在 `§14.3` 增补 `B=10,000` 句级 Paired Bootstrap 与 NIST `sclite` MAPSSWE 判定框 |
| **`R2-P1-16`** | **结构前置失衡 / 冗余 / 综述墙过载** | `Ch10 §10.4` (`L450-813`)；`Ch11` ↔ `Ch12`；`Ch15` (`L285-300, 553-564`)；`Ch16` (`L192-193, 379-386, 560-568, 671-680`)；`Ch19` (`L1-20, 143-151, 193-198, 272-279, 427-437`) | ① `Ch10 §10.4` 主干连续平铺 8 种 RL 变体；② `Ch11↔Ch12` 在级联瀑布（`6 vs 11` 处）、客户端 AEC（`22 vs 29` 处）、幻影上下文 KV 回滚（`23 vs 25` 处）跨章重复展开；③ `Ch15/16/19` 为 `0` 个综述 `<details>` 折叠块（`Ch15:564` 触发 `style_lint` `survey_wall`），且 `Ch19` 中英缺章首双轨阅读路线盒 | `W3-S04`、`W3-S06`、`W3-S09` 逐行映射核实 | `High` | 初学者在核心后训练章与前沿章陷入“变体与论文报菜名疲劳”，抓不住主干推导 | **`Justified Major Restructure`（受控结构级减负手术）**：① `Ch10 §10.4` 主干仅留 `GRPO + GSPO + 4 行差分表`，将 1D Flow-GRPO SDE 数值步与 DiffRO 展开下沉 `<details>`；② `Ch11↔Ch12` 执行 SSOT 归口（级联瀑布与客户端 AEC 归 `Ch12`、幻影 KV 回滚与 TRP 归 `Ch11`，另一章改 2 行交叉引用，保留证据锁锚点句）；③ `Ch15/16/19` 12 处文献表/段包入 `📚 扩展阅读 <details>`，并为 `Ch19` 中英补齐章首双轨阅读盒 |
| **`R2-P1-17`** | 缺失 / 双语文档漏节与可读性 | `docs/learning-path-en.md` (`L1-63`) vs `docs/learning-path.md` (`L1-84`) | 英文版在 `## Transfer the reasoning` 后直接结束，整节漏译中文版第 7 个二级标题 `## 结合章节代码与综合实战`（`L65-84`：衔接 `student/`、`--custom-*` 音频与 `HB-07`），且双语四站正文均为电报短句 | 主线程与 `W3-S09` 全文比对坐实 | `High` | 英文初学者读完学习路径不知如何启动填空工作台、自定义试听和综合实战手册 | **`Small Fix`**：为 `docs/learning-path-en.md` 补译完整第 7 节 `## Combining Chapter Code with the Capstone Project`，并将中英四站电报短句润色为自然清晰的初学者导学段 |
| **`R2-P1-18`** | 错误 / 离线站内搜索精度与分词失灵 | `site/site_search.js:111, 179`；`site_en/site_search.js:111, 179`；`scripts/site_search.py` | ① `L179` 裸 `indexOf` 无词边界：英文站搜 `"WER"` 返回 **`660` 条噪声**（命中 `323/338` 题的 `"answer"`），搜 `"RL"` `603` 条，搜 `"MOS"` 首屏全是 `Moshi/Mimi`；② `L111` 仅按空白切词：搜 `"混叠采样"` **`0` 条**，`"KV-Cache"` 比 `"KV Cache"` 少 `88%`，英文站搜中文术语 `0` 条 | `W2-S08` Node 实跑 25 组真实检索词取证 + `W3-S10` 安全约束核实 | `High` | 初学者在静态站检索音频领域最核心的短缩写（`WER/CER/MOS/RL/VAD/AEC`）与中文复合词时体验崩坏 | **`Small Fix`**：在 `scripts/site_search.py`（模板生成源）对 `<=4` 字符纯拉丁缩写启用词边界加权/过滤，对连字符做归一化切分，对 `\u4e00-\u9fff` 连续串做 CJK 2-gram 切分并在双站共享双语关键词字段（严守 `test_phase2_regressions.py`：**零 `.innerHTML`**、**`site_en/site_search.js` 零字面 CJK 字符**） |
| **`R2-P1-19`** | 音频瑕疵 / 真人语音切片尾部硬截断爆音 | `assets/audio/real_voice/rv_001_{20,50,80}.wav`, `rv_002_{20,50,80}.wav`, `rv_003_{20,80}.wav` (`8/9` 段) + `MANIFEST.json` | 8 段 `2.40 s` 切片在第 `38,399` 采样点非零硬截断（`trail_sil_ms = 0`），最重 `rv_002_80.wav` `x[-1] = -0.16470`（`-15.7 dBFS` 阶跃）、`rv_001_80.wav` `x[-1] = +0.12967`（`-17.7 dBFS`） | `W2-S07`、主线程 PCM 抽检、`W3-S09` 三方波形验证 | `High` | 戴耳机对比“干净真人锚点 vs 流式分块边界爆音反例”时，干净真人音结尾自己就会炸出一声咔嗒爆音 | **`Small Fix`**：对 `assets/audio/real_voice/*.wav` 末尾 `15 ms`（`240` 个采样点）施加半余弦平滑淡出包络（保持首点、时长、采样率、文件名与 LibriVox 署名不变），同步刷新 `assets/audio/real_voice/MANIFEST.json` SHA-256 |
| **`R2-P1-20`** | 视觉排版碰撞 / 定量图框盖点与线穿字 | `scripts/make_quant_part2.py:1280-1291` (`fig53(a)`), `L769,813` (`fig49`)；`scripts/make_quant_part1.py:1670` (`fig17`), `L3745,3752` (`fig41(b)`) | ① `fig53(a)` 蓝色 `61.0 万分/月` 框直接盖在红色 `34.7 万` 数据圆点上；② `fig49` 左绘 `pause_tor_synth` 右绘 `pause_tor_candor` 却漏标 `Synth`；③ `fig17` 帕累托线穿 `BigCodec (80 Hz, 1-cb)`；④ `fig41(b)` `CLAP-FAD = 2.5` 与左下角标切穿两条曲线 | `W2-S01, S02` `view_file` 目检 + `W3-S07` 跨槽独立目检坐实 | `High` | 直接遮挡关键盈亏平衡点或造成跨子图同模型数值矛盾错觉 | **`Small Fix`**：按 `W3-S07` 坐标补丁重排 `fig53` 蓝框至 `(tx_mult=1.22, ty=0.052)`、`fig49(a)` 纵轴补 `(Synth)` 并统一 `Nemotron` 命名、`fig17` `BigCodec` 偏移改 `(10, 14)`、`fig41(b)` 阈值字上移至 `2.86` 且角标改右下 `(290, 1.05)`，重绘中英 PNG |
| **`R2-P1-21`** | 视觉碰撞与概念消歧缺失 | `scripts/concept_part4.py:372` (`fig131`), `L1090` (`fig136`)；`concept_part5.py:1208` (`fig150`)；`concept_part1.py:2291` (`fig103`) | ① `fig131` 箭头杆直穿 `+X` 且频率轴裸标角度 `φ₁, φ₂`；② `fig150` VAP `2.0 s` 热图柱标窗宽 `0.2/0.4/0.6/0.8s` 易误读为累计 `0.8s`；③ `fig103` `[16,24,24] · 40 ms` 漏标 `Qwen2.5-Omni`（紧邻 `fig102` `Qwen3-Omni [24,20,20] · 80 ms`）；④ `fig136` 漏标 `(KAIST 26-01)` / `(ZJU/Kling 26-03)` | `W2-S03, S04` `view_file` 目检 + `W3-S07` 跨槽独立目检坐实 | `High` | 相邻概念图参数冲突无归属、物理量纲（频率 vs 角度、窗宽 vs 时刻）易混 | **`Small Fix`**：`fig131` `+X` 偏移改 `(-0.22,-0.14)` 且横轴刻度改 `$f(\phi_1), f(\phi_2)$`；`fig150` 改标累计区间 `0–0.2s, 0.2–0.6s, 0.6–1.2s, 1.2–2.0s`；`fig103` 副标题补 `Qwen2.5-Omni`；`fig136` 补机构年月与 BT.1359 差值方向 |
| **`R2-P1-22`** | PDF 出版级分页瑕疵 | `scripts/build_pdf.py:167-168`（关联 `tests/test_build_site_and_pdf.py:684`）→ `dist/omni-lm-tutorial{,-en}.pdf` | 章末参考文献仅溢出 1–2 条（2–3 行文字）即独占整张 A4 页，导致全书出现 **`21` 张 `>65%` 空白页**（ZH `13` 张、EN `8` 张：ZH p.960 `92.1%` 空白仅 3 行、EN p.317 `92.4%` 空白、EN p.1182 `90.3%` 空白） | `W2-S09` `2,644` 页扫描 + `150 DPI` 栅格目检 + `W3-S09` `pypdf` 独立核实 | `High` | 纸质打印或平板翻阅时频繁翻到顶端只有两行文献、整页雪白的尾页 | **`Small Fix`**：将 `build_pdf.py:167-168` `.tutorial-bib-list` 微调为 `font-size: 0.855em; line-height: 1.32;`（列项间距微收），**同提交同步更新 `tests/test_build_site_and_pdf.py:684` 正则断言**，一举回收十余张近全空尾注页 |
| **`R2-P1-23`** | 台账口径残缺与 `pending` 未闭环 | `reports/snapshots/2026-12.json`；`reports/claim_readings.json` (`id: "rt-cap"`) | ① `2026-12.json` 仅存 `H_HA=0` 盈亏平衡 `278,000 / 517,000 / 1,071,000 min/mo`，漏存 `Ch12` 式 `(12-18)` 与 `fig53` 主推的 `$5,110/月` 双卡 HA 口径 `346,915 / 609,981 / 1,119,197 min/mo`；② `claim_readings.json` 残留 1 条 `review: "pending"`（旧 `gpt-realtime-2.1` `$0.110/$0.470` 历史区间） | `W2-S10` 算术重算核实 | `High` | 下游脚本或读者读取 JSON 快照得到与正文/图 53 相差 `24.9%` 的单卡无容灾数字 | **`Small Fix`**：在 `2026-12.json` 显式并列存储 `breakeven_min_no_ha_floor` 与 `breakeven_min_dual_gpu_ha`（注 `$5,110/mo` 底盘）；对 `rt-cap` 核清推算公式依据并将状态闭环为 `analytical_bound_verified`（或在正文明确标注为理论最坏缓存失效模型上界） |
| **`R2-P1-24`** | 自动化门禁架构盲区 | `scripts/quality_check{,_en}.py`, `style_lint.py`, `audit_figure_layout.py`, `portable_figure_report_checks.py`, `tests/` | 现有 `69` 脚本 + `759` 单测对本轮 `P0/P1` 全部绿灯放行（8 大盲区：手册 `pip`/`import` 版本、EN 十六进制码点、`<details>` 邻句重复、速查表宿主持有、`docs/*-en.md` H2 对称、`Line2D/Arrow` 穿字、搜索词边界/CJK 2-gram、全仓统计数字真值同步） | `W2-S04`、`W2-S08`、`W3-S10` 门禁源码取证 | `High` | 若不补齐防回归门禁，后续任何增量修订都可能再次引入同类跨版本/碰撞/伪翻译回退 | **`Small Fix`（门禁加固）**：按 §6.4 精确落点新增 8 项轻量确定性静态检查与回归单测，纳入 `run_portable_ci.py` |

---

### 5.3 `P2` 精细打磨·题名与统计同步·代码体验·微排版改进总表（26 项）

| 编号 | 类别 | 精确资产位置 (`file:line`) | 问题证据与一手核验口径 | 置信度 | 初学者影响与 `Small Fix` 修复规格 |
|---|---|---|---|---|---|
| **`R2-P2-01`** | 过时统计数字漂移 | **全仓 `18` 处**：`AGENTS{,_EN}.md:33` (`668`)；`README.md:69` / `README_EN.md:75` (`153` `<audio>`)；`.agents/skills/omni-exercises-and-kernels/SKILL.md:29` (`668+`)；`docs/pdf-reading-check{,-en}.md:24-25` (`1,244/1,295` 页)；`docs/release-verification.md:7,64` (`634` 单测, `1,244/1,295` 页)；`scripts/README.md:86,102,117` & `scripts/README_EN.md:90,106,121` (`68` 套件, `668+` 单测, `1,244/1,295` 页)；`docs/bilingual-review.md:29` (`544+137` 公式) | `W3-S09` 全仓扫描对比 `HEAD=58d4189` 实测真值（`73` 套件/`759` 单测、`162` DOM `<audio>`、`1,294/1,350` PDF 页、主章 `530 \tag + 178` 无编号块） | `High` | 统一在 Stage B 收官阶段（Phase B3 重建 PDF 与新单测落盘后）以脚本自动回填最新精确真值并加单测防漂移 |
| **`R2-P2-02`** | 锁表许可标注模糊 | `codes/SOURCES.lock.json` (`C2-05 MoonshotAI/Kimi-Audio`) | 现标 `"MIT (custom) & Apache-2.0"`；上游 README（https://github.com/MoonshotAI/Kimi-Audio ）与 `Kimi-Audio-Evalkit/LICENSE` 确认为 Qwen2.5 衍生代码 `Apache-2.0` + 其余 `MIT`（根仓 `LICENSE` 逐字节原文标 **`待核实`**） | **`待核实`**（根文件字节）/ `High`（README） | `permissive` 分层维持不变；将描述规范化为 `"MIT & Apache-2.0 (Qwen2.5-derived)"` |
| **`R2-P2-03`** | 文献题名版本微滞后 | `chapters/05_*.md:1466` & `chapters_en/05_*.md:1447`（Ref #29 `arXiv:2610.35042`）；`codes/chapters/ch00/research{,_en}/01_*.md:656/657`（`arXiv:2409.12117`） | `2610.35042` 2026-12 v2 HTML（https://arxiv.org/html/2610.35042 ）已由 v1 *SimPOTrans* 更名 *SimEvolve*；`2409.12117` 现写缩写 `*Low Frame-rate Speech Codec (LFSC)*` | `High` | `Ch05` Ref #29 更新为 v2 题名 *SimEvolve*（括注 `v1: SimPOTrans`）；`HB-01` 补全 `2409.12117` 完整论文题名 |
| **`R2-P2-04`** | 缺失教学脚手架示例 | `chapters{,_en}/10_sft-preference-and-audio-rl.md:200-210` (`§10.2.2`) | 现有式 `(10-7)` 仅示范 Moshi 并行多流表，缺 HuggingFace/PyTorch 生态最常见的交错多轮 `<\|audio_bos\|>...<\|audio_eos\|>` + 用户轮 `labels = -100` 掩码表 | `High` | 在式 `(10-7)` 后增补 1 张 7 行紧凑的交错多轮 `input_ids` vs `labels (-100)` 掩码对照表 |
| **`R2-P2-05`** | 跨篇导语轻微重复 | `README{,_EN}.md`、`00_overview.md`、`00a_quickstart.md`、`01_problem-definition.md` | `1,150 ms` 级联 vs `320 ms` 原生延迟对比在前 4 篇入口文档重复出现 `15+` 次 | `High` | `00_overview` 与 `00a_quickstart` 精简为 1 句回指 `Ch01 §1.1`，把完整物理拆解留给 `Ch01` |
| **`R2-P2-06`** | 跨节参数口径与文件名未注 | `chapters{,_en}/02_*.md:117 vs 845` (`6.515×` vs `6.525×`)、`L573 vs 1252` (`BF16` vs `FP16`)；`chapters{,_en}/03_*.md:571-572` (`ch19_mandarin_4tones_*.wav`) | `Ch02` 正文按 80-band 算 `6.515×`、`E02-01` 按 `N_fft=1024, 128-band` 算 `6.525×` 未互注；`Ch03` 直接嵌入 `ch19_*` 文件名未说明跨章共享声调基准 | `High` | 在 `Ch02:117/845` 与 `E02-16` 加半句参数口径注记；在 `Ch03:571` 括注“复用第 19 章普通话四声合成基准音频” |
| **`R2-P2-07`** | 单位笔误与阶数补注 | `chapters/17_safety-watermarking-privacy.md:435`（EN `L426`）；`L647` | `rv_003_80.wav` 偏移 `offset_seconds: 80` 被写成 `@ 80%`；VoicePrivacy 2020 B2 McAdams 基线（`arXiv:2011.01130v2`）宜在 `L647` 显式标明标准 `LPC 20` 阶 | `High` | `@ 80%` 更正为 `@ 80 s`；`L647` 补注 `（LPC 阶数 P = 20，f_s = 16 kHz）` |
| **`R2-P2-08`** | 总体/样本统计符号同名 | `chapters/22_appendix-advanced-math.md:939 vs 990,998,1069`（EN `L901 vs 948,956,1029`） | `verify_gate3.py` 闭式理论峰度 `38.27` 与 `N=50,000, seed=2026` 有限样本峰度 `34.14` 均写作 $\kappa$ | `High` | 将有限样本读数统一记为 $\hat{\kappa}_{N=50\mathrm{k}} = 34.14$，并补半句说明重尾四阶矩有限样本下偏特性 |
| **`R2-P2-09`** | 英文长括号嵌套过密 | `chapters_en/02_*.md:110`；`13_*.md:625` (12 对)；`14_*.md:548` (11 对), `601, 707` (13 对), `713`；`19_*.md:467`；`22_*.md:175` | `W3-S05` 与 `W3-S09` `style_lint.py` 软告警精确命中 8 处英文超长/多重括号句（中文版 `0` 处） | `High` | 将句内多重括号拆解为短分句或紧凑无序列表，清零英文 `long_paren` 软告警 |
| **`R2-P2-10`** | 小数截断而非四舍五入 | `codes/chapters/ch16/chapter16_experiments.py:598-599` (`E16-08` `try_it` `7.89` vs `7.8969`)；`chapters{,_en}/17_*.md` (`E17-04` `0.89252` vs `0.892525`) | 主线程与 `W3-S08` 实跑确认：`7.8969` 应四舍五入为 `7.90`（或写 `7.897`），`0.892525` 宜写满 6 位 `0.892525` | `High` | 更新 `E16-08` `try_it_zh/en` 为 `7.90`（`7.8969`），同步 `E17-04` 6 位小数 |
| **`R2-P2-11`** | 填空提示过度喂饭泄露代码 | `codes/chapters/{ch03,ch04,ch07,ch08,ch09,ch15,ch16}/` 下 `E03-03, E04-02, E07-16, E08-03, E09-03, E15-07, E16-03` 的 `hint_zh/en` | 7 道学生填空提示直接给出了逐字符可粘贴的 NumPy 代码行（如 `vr_unit - Q @ (Q.T @ vr_unit)`） | `High` | 将 `hint_zh/en` 中的裸 Python 代码式改写为数学符号与维度分解提示，保留思考空间 |
| **`R2-P2-12`** | 单章 CLI 微超 `0.6s` 预算 | `codes/chapters/{ch07,ch10,ch17}/chapter*_experiments.py` | 实测全量运行耗时 `ch17` `0.71–0.82s`、`ch10` `0.48–1.01s`、`ch07` `0.65–0.74s`（`AGENTS.md` 目标 `<= 0.6s`） | `High` | 将热点蒙特卡洛/网格循环向量化为单次 NumPy 广播（严保固定随机种子输出数值逐位不变） |
| **`R2-P2-13`** | 历史旧章号键名与未索引扩展题 | `codes/chapters/ch10/chapter10_experiments.py:273` (`stage2_total_loss_eq11_7` ↔ `scripts/exercise_numeric_checks.py:248`)；`appendix_b/core/cascade_triage.py:512` (`e20_08_`)；`Ch09` 4 道 CLI 扩展 `E09-10/11` | 旧版章号重排遗留内部标识符；`Ch09` 正文未提示 CLI 额外提供 4 道扩展实验 | `High` | `ch10` 与 `exercise_numeric_checks.py:248` 原子同改（或双键兼容）为 `eq10_7` 并刷新 `fig57` 摘要；`cascade_triage.py` 修正前缀；`Ch09` 习题导语补 1 句 CLI 扩展说明 |
| **`R2-P2-14`** | 音频脚本直接运行入口与响度提示 | `codes/chapters/ch02..ch19/generate_ch*_audio.py`（17 套缺 `REPO_ROOT` `sys.path`；`ch02/07` 缺 `--output-dir`）；`Ch03/Ch06` 播放器旁注 | 不带 `PYTHONPATH=.` 直接 `python codes/chapters/ch06/generate_ch06_audio.py` 报 `ModuleNotFoundError`；`Ch06` 真人音与过冲反例 RMS 相差 `+15.5 dB` | `High` | 17 套音频脚本对齐 `ch00` 顶部 4 行 `REPO_ROOT` 注入并为 `ch02/07` 补 `--output-dir`；`Ch03/Ch06` 大动态反例播放器旁加“注意适度调低耳机音量”温情提示 |
| **`R2-P2-15`** | 首页 SVG 微小字号 `<10px` | `assets/readme/course-cover{,-still}{,-en}.svg`（各 16 处 `8.4–9.5px`）；`duplex-compare{,-en}.svg`（各 2 处 `9.8px`） | `W2-S07` SVG 文本节点审计确认（`0` 重叠，仅次级角标字号偏小） | `High` | 将 `<10px` 徽章字号统一微调放大至 `10.0–10.5px` 并同步重跑 SVG 边界检查 |
| **`R2-P2-16`** | 英文定量图术语直译歧义 | `scripts/figure_en_translations.json:1793` → `figures_en/fig62_ch12_fewstep_distill_nfe.png` | 中文 `"准无损听感线 UTMOS ≈ 4.05"` 被译成 `"Near-transparent line UTMOS ≈ 4.05"`（英文读者易误读为线条半透明） | `High` | 改为 `"Near-lossless quality line $\\mathrm{UTMOS} \\approx 4.05$"` 并重绘 `fig62_en` |
| **`R2-P2-17`** | 英文概念图单复数与标题语法 | `scripts/concept_part1.py:1533` (`fig97_en` 第 ② 列 `"125 token (12.5 Hz)"`)；`scripts/figure_en_translations.json:2336` (`fig138_en` `"Tokenizers' bias"`) | 主线程查明 `concept_part1.py:1533` 因无汉字直通英文图致漏复数 `s`；`fig138_en` 标题大小写与所有格生硬 | `High` | 在 `figure_en_translations.json` 为 `concept_part1.py:1533` 补 `"125 tokens (12.5 Hz)"` 映射（或源串改 `tokens`），`L2336` 改 `"Four orthogonal domain-shift axes breaking clean-speech tokenizer bias"` |
| **`R2-P2-18`** | 定量图局部贴边与认识论徽章微调 | `make_quant_part1.py`（`fig02(a), 06(b), 08(b), 14(a), 18(b), 19(a), 30(a), 32, 35(a), 40`）& `make_quant_part2.py`（`fig45(b), 46(b), 59, 61(c), 64_en(b), 66(a), 69(b), 75(b), 77(a), 82b_en(b)`） | 局部文字距框线/柱顶 `<3px`（如 `fig08(b)` `54.2/53.6`、`fig46(b)` `WAIT/DUAL` 越窄带），以及 `fig14(a)/18(b)` 仿真面板标 `"实测"`、`fig30/32/35/40` 补 `(机理示意)` | `High` | 在定量图打磨槽一次性微调 `xytext` 偏移 3–8 pt，仿真面板 `"实测"` 改 `"仿真/解析"` 并补齐机理徽章 |
| **`R2-P2-19`** | 概念图局部贴边与符号统一微调 | `concept_part{1..5}.py`（`fig109, 118, 120, 124(b), 140, 143, 144, 159(a), 163(a), 167`） | `fig124(b)` 绿线从灰色 `skip` 框引出、`fig118` 用 `$\tau$` 表阈值撞 `N2` 且英译左右栏不一致、`fig143` `Skip` 缺白底、`fig163(a)` 内嵌谱压单位圆、`fig120` 裸 `T_play` 等 | `High` | 在概念图打磨槽逐处微调引线起点、白底 halo、`$P_{\mathrm{barge}} < \theta_{\mathrm{barge}}$` 与 `$T_{\mathrm{play}}$` 数学字体 |
| **`R2-P2-20`** | 聚合报告版本号类型不一 | `reports/quant_part1_data.json` vs `reports/quant_part2_data.json` | `part1` `"schema_version": 1`（整数）vs `part2` `"schema_version": "1.0.0"`（字符串） | `High` | 统一为字符串 `"1.0.0"`（同步检查读取脚本兼容性） |
| **`R2-P2-21`** | 定价快照派生字段与 TSV 行号格式 | `reports/snapshots/2026-12.json`（2 项 TTS）；`reports/paper_readings.tsv:201, 426, 595` | `Mistral Voxtral Mini TTS 3` 与 `MiniMax Speech 2.5/2.6 Turbo` 缺 `est_usd_per_call_min`；TSV 有 3 行写 `start-end` 区间而非单锚点整数行 | `High` | 补齐 2 项 TTS 派生每分钟成本字段；TSV 3 行统一为起始整数行号 |
| **`R2-P2-22`** | `HB-04` 指标开关提示与综述软告警 | `codes/chapters/ch00/research{,_en}/04_serving_edge_and_voice_agents.md:472, 596-605` | `L596-605` 读 Pipecat `MetricsFrame` 宜显式提醒 `PipelineParams(enable_metrics=True)`；中文 `L472` 含 5 个 arXiv 触发 `style_lint` 唯一手册软告警 | `High` | `L596` 补 1 行 `enable_metrics=True` 说明；`L472` 文献列举拆句或折入 `<details>` 清零软告警 |
| **`R2-P2-23`** | PDF 超宽表缩字偏小（`~6.15 pt`） | `scripts/pdf_math.js:397-398` | `>=8` 列宽表字号降至 `8.2px`，乘页面 `0.75` CTM 后物理字号仅 `6.15 pt` | `High` | 对 `>=8` 列表优先启用单元格换行与紧凑 `padding`，将最小字号底线抬升至 `9.0–9.2px`（物理 `~6.8–7.0 pt`）同时保 `0` 右越界 |
| **`R2-P2-24`** | PDF 列表项页顶单词孤行 | `scripts/build_pdf.py:164`（中文 p.438、英文 p.1190 `four.`、p.1269 `rule.`） | CSS `orphans: 3; widows: 3;` 仅作用于 `p`，未覆盖 `li` | `High` | 将选择器扩为 `p, li { orphans: 3; widows: 3; }` |
| **`R2-P2-25`** | PDF `/StructTreeRoot /Link` `/Alt` 与长式间距 | `scripts/build_pdf.py` 结构树后处理；`Ch22` 式 `(22-2)`（ZH p.1255 / EN p.1311） | 批注字典已有 `/Contents`，但结构树 `/Link` 节点（`4,514` ZH / `4,445` EN）未镜像写入 `/Alt`；式 `(22-2)` 与右编号仅距 `~8 pt` | `High` | 结构树后处理将 `/Contents` 同步镜像至 `/Link` 结构节点 `/Alt`；式 `(22-2)` 用 `\!\!` 或双行 `aligned` 留出舒适编号间距 |
| **`R2-P2-26`** | 离线搜索索引单文件体积偏大 | `scripts/site_search.py` → `site{,_en}/search_index.js`（`4.45 MB` / `4.19 MB`） | 全文段落未去重冗余空白与代码块噪声，首屏加载 4.4 MB JS 偏重 | `Medium` | 压缩索引键名（单字母短键）并截断大段纯代码字面量，在不损失正文/习题检索召回前提下将体积压降 `35%–50%` |

---

## 6. Stage B 多阶段、10 槽位严格互斥再改版施工总路线图（Zero-Conflict Construction Blueprint）

### 6.1 Stage B 五大防踩雷工程铁律（由 `W3-S10` `73` 套测试套件压力测试导出）

1. **严禁并行槽位同时修改共享聚合文件**：`reports/*.json`、`reports/*.tsv`、`site{,_en}/*`、`figures{,_en}/*.png`、`dist/*.pdf`、`README*`、`AGENTS*` 一律不得在并行叶槽中手改，统一在 **Phase B3 主线程串行重生成检查点** 原子产出。
2. **源码 SHA-256 级联刷新铁律**：`scripts/figure_dependencies.py` 对 `make_quant_part2.py` 导入的 Python 文件做**整文件哈希**——凡修改 `cli_runner.py`（影响 `fig57,61,69,87,160`）、`ch12/core/latency_simulator.py`（影响 `fig50,52,53`）、`ch10/chapter10_experiments.py`（影响 `fig57`）、`ch14/chapter14_experiments.py`（影响 `fig160`），**必须在 Phase B3 重跑 `make_quant_part2.py` 刷新 `reports/quant_part2_data.json`**。
3. **测试硬锁同改铁律**：① 修改 `scripts/build_pdf.py` `.tutorial-bib-list` 字号/行距时，**必须同槽同步更新 `tests/test_build_site_and_pdf.py:684` 的 `assertRegex`**；② 修改 `ch10` `stage2_total_loss_eq11_7` 时同步更新或兼容 `scripts/exercise_numeric_checks.py:248`；③ 修改 `ch09` `matched_bands_ab_of_16` 时同步更新或兼容 `codes/chapters/ch09/student/__init__.py:114`；④ 修改 `Ch05_en:800` `E05-01` 题面时保持 `chapter05_experiments.py` `cer_zh_pct == 25.0` 不变（保 `test_codes_ch05.py:424`）。
4. **站内搜索红线铁律**：升级 `scripts/site_search.py` 生成双站 `site_search.js` 时，**严禁出现任何 `.innerHTML` 赋值**，且 **英文站 `site_en/site_search.js` 严禁包含任何字面 CJK 字符**（CJK 区间一律写 ASCII 转义 `[\u4e00-\u9fff]`），否则 `tests/test_phase2_regressions.py:687-752` 立即失败。
5. **证据行锁不破损铁律**：在 `Ch10/11/12/15/16/19` 折叠文献墙或归口重复段时，凡被 `reports/claim_readings.json` 或 `paper_readings.tsv` 锁定的锚点原句保持原文字符不变（可外包 `<details>`，因 `<details>` 仅平移行号而不改锚点行文本 SHA-256），全部 Markdown 冻结后统一运行一次 `scripts/relocate_evidence_lines.py` 即可 100% 自动重定位！

### 6.2 四阶段串并结合施工拓扑（Phase B1 → B2 → B3 → B4）

```
Phase B1（10/10 满额并发 · 代码/绘图源码/音频/搜索/PDF样式/门禁加固 · 0 文件冲突）
   │  专注修改 codes/**/*.py、scripts/*.py、assets/audio/real_voice/*.wav、assets/readme/*.svg 与新增门禁测试
   ▼
Phase B2（10/10 满额并发 · 50 篇主章 + 16 篇手册 + 17 篇 docs 双语正文精修与结构减负 · 0 文件冲突）
   │  专注修改互斥分片的 chapters{,_en}/*.md、codes/chapters/ch00/research{,_en}/*.md、docs/*.md
   ▼
Phase B3（主线程串行确定性重生成与全仓统计回填检查点）
   │  1) 重绘全部受影响定量/概念双语 PNG（make_quant_part{1,2}.py + concept_part{1..5}.py）→ 刷新 99 JSON & quant_part{1,2}_data.json
   │  2) 刷新 assets/audio/real_voice/MANIFEST.json + 更新 2026-12.json / claim_readings.json / paper_readings.tsv / SOURCES.lock.json
   │  3) 运行 scripts/relocate_evidence_lines.py 同步 1,131 条证据行锁
   │  4) 运行 scripts/build_site.py + build_site_en.py（生成新 site_search.js 与 search_index.js）
   │  5) 运行 scripts/build_pdf_both.py 重建双卷 PDF/UA-1 合订本，提取最新精确页数/单测数/播放器数一次性回填全仓 18 处统计数字并复编 PDFSourceDigest
   ▼
Phase B4（全量门禁、跨槽视觉/听觉终审与零回归验收）
      运行 759+ 全量 pytest、quality_check{,_en}.py、style_lint.py --fail-on-soft、audit_figure_layout.py（含新线穿字检查）、
      portable_figure_report_checks.py、export-labs.mjs --check，并对重绘 PNG 与新 PDF 尾页做 view_file 多模态终检
```

### 6.3 `Phase B1` 与 `Phase B2` 双波 10 槽严格互斥文件所有权矩阵（覆盖全部 `52` 项 `P0/P1/P2`）

#### 第一波并行施工：`Phase B1`（代码·绘图源码·音频·搜索·PDF 引擎·门禁加固，10 槽 `0` 交集）

| 槽位 | 独占可写文件边界（严禁越界） | 负责闭环的问题编号 | 槽内自检命令 |
|---|---|---|---|
| **`B1-S01`** | `codes/chapters/ch09/chapter09_experiments.py`, `codes/chapters/ch09/student/__init__.py`, `codes/chapters/ch10/chapter10_experiments.py`, `scripts/exercise_numeric_checks.py` | `R2-P1-11`, `R2-P2-12` (`ch10`), `R2-P2-13` (`ch10`) | `pytest tests/test_codes_ch09.py tests/test_codes_ch10.py` |
| **`B1-S02`** | `codes/chapters/ch12/core/latency_simulator.py`, `codes/chapters/ch14/chapter14_experiments.py`, `codes/chapters/ch16/chapter16_experiments.py`, `codes/chapters/ch07/chapter07_experiments.py`, `codes/chapters/ch17/chapter17_experiments.py` | `R2-P1-10`, `R2-P1-13`, `R2-P2-10` (`ch16`), `R2-P2-12` (`ch07, ch17`) | `pytest tests/test_codes_ch07.py tests/test_codes_ch12.py tests/test_codes_ch14.py tests/test_codes_ch16.py tests/test_codes_ch17.py` |
| **`B1-S03`** | `codes/chapters/appendix_b/verify_appendix_b.py`, `codes/chapters/appendix_b/core/cascade_triage.py`, 以及 `ch03, ch04, ch07, ch08, ch15, ch16` 对应 `student/` 提示字符串文件（不含 `ch09`） | `R2-P1-09`, `R2-P2-11`, `R2-P2-13` (`appendix_b`) | `pytest tests/test_appendix_b.py tests/test_student_mode.py` |
| **`B1-S04`** | `assets/audio/real_voice/*.wav`, `assets/audio/real_voice/MANIFEST.json`, `codes/chapters/ch02..ch19/generate_ch*_audio.py`, `assets/readme/*.svg` | `R2-P1-19`, `R2-P2-14` (脚本), `R2-P2-15` | `python3 scripts/audit_audio_inventory.py && pytest tests/test_phase3_regressions.py` |
| **`B1-S05`** | `scripts/make_quant_part1.py` | `R2-P1-02` (`fig08`), `R2-P1-20` (`fig17, fig41`), `R2-P2-18` (`fig02..40`) | 单图干跑 + `audit_figure_layout.py` 子集 |
| **`B1-S06`** | `scripts/make_quant_part2.py` | `R2-P1-20` (`fig49, fig53`), `R2-P2-18` (`fig45..82b`), `R2-P2-20` | 单图干跑 + `audit_figure_layout.py` 子集 |
| **`B1-S07`** | `scripts/concept_part1.py`, `scripts/concept_part3.py`, `scripts/concept_part4.py`, `scripts/concept_part5.py`, `scripts/figure_en_translations.json` | `R2-P1-04` (`fig136`), `R2-P1-06` (`fig123`), `R2-P1-21` (`fig103, 131, 136, 150`), `R2-P2-16` (`fig62_en`), `R2-P2-17` (`fig97_en, 138_en`), `R2-P2-19` | `concept_part*.py` 干跑 + 翻译字典无 CJK 校验 |
| **`B1-S08`** | `scripts/site_search.py`, `tests/test_site_search_precision.py`（新增） | `R2-P1-18`, `R2-P2-26` | `pytest tests/test_phase2_regressions.py tests/test_site_search_precision.py` |
| **`B1-S09`** | `scripts/build_pdf.py`, `scripts/pdf_math.js`, `tests/test_build_site_and_pdf.py` | `R2-P1-22`, `R2-P2-23`, `R2-P2-24`, `R2-P2-25` (结构树 `/Link /Alt`) | `pytest tests/test_build_site_and_pdf.py` |
| **`B1-S10`** | `scripts/audit_figure_layout.py`, `scripts/quality_check.py`, `scripts/quality_check_en.py`, `scripts/style_lint.py`, `scripts/portable_figure_report_checks.py`, `tests/test_round2_gate_upgrades.py`（新增） | `R2-P1-24`（全部 8 项防回归门禁升级，见 §6.4） | `pytest tests/test_round2_gate_upgrades.py` |

#### 第二波并行施工：`Phase B2`（双语正文·研究手册·配套文档精修与结构减负，10 槽 `0` 交集）

| 槽位 | 独占可写 Markdown 边界（中英成对同槽，保证 100% 双语同步） | 负责闭环的问题编号 |
|---|---|---|
| **`B2-S01`** | `codes/chapters/ch00/research{,_en}/01_*.md`, `04_*.md`, `07_*.md` | **`R2-P0-01`** (`HB-07` `1.18.0` 全量修复), `R2-P2-03` (`HB-01`), `R2-P2-22` (`HB-04`) |
| **`B2-S02`** | `chapters{,_en}/00_overview.md`, `00a_quickstart.md`, `00_math-foundations.md`, `01_problem-definition.md` | `R2-P1-02`, `R2-P1-03`, `R2-P1-08` (`00a`), `R2-P2-05` |
| **`B2-S03`** | `chapters{,_en}/02_acoustic-frontends-ssl.md`, `03_discrete-audio-tokenizers.md`, `05_asr-translation-speaker.md`, `06_tts-speech-generation.md` | `R2-P1-01` (`Ch05_en:800`), `R2-P1-07` (`Ch06:78`), `R2-P1-12` (`Ch02,03,06`), `R2-P2-03` (`SimEvolve`), `R2-P2-06`, `R2-P2-09` (`Ch02_en`), `R2-P2-14` (`Ch03,06` 音量提示) |
| **`B2-S04`** | `chapters{,_en}/08_music-sfx-av-generation.md`, `09_data-engineering-and-multimodal-pretraining.md` | `R2-P1-04` (BT.1359 跨章符号对齐), `R2-P1-12` (`Ch08`), `R2-P2-13` (`Ch09` 4 道扩展题说明) |
| **`B2-S05`** | `chapters{,_en}/10_sft-preference-and-audio-rl.md` | `R2-P1-05` (`DAPO/CISPO` $\beta_{\mathrm{KL}}=0$), `R2-P1-07` (`Ch10_en:508`), **`R2-P1-16` (`§10.4` RL 变体折叠减负)**, `R2-P2-04` (`labels=-100` SFT 掩码表) |
| **`B2-S06`** | `chapters{,_en}/11_full-duplex-dialogue.md`, `12_voice-agent-engineering.md` | **`R2-P1-16` (`Ch11↔Ch12` 四大主题 SSOT 去重与交叉引用)**, `R2-P1-12` (`Ch11`), `R2-P1-13` (`Ch12` GE 说明) |
| **`B2-S07`** | `chapters{,_en}/13_streaming-serving-edge.md`, `14_evaluation-benchmarks-selection.md` | `R2-P1-14` (`QuaRot/SpinQuant` + `2×2` Hadamard + `KIVI`), `R2-P1-15` (ASR Paired Bootstrap/MAPSSWE + MUSHRA `BS.1534-3`), `R2-P1-12` (`Ch13,14`), `R2-P2-09` (`Ch13_en, 14_en`) |
| **`B2-S08`** | `chapters{,_en}/15_spatial-array-enhancement-bridge.md`, `16_continuous-and-diffusion-audio-lm.md`, `17_safety-watermarking-privacy.md` | **`R2-P1-16` (`Ch15, Ch16` 8 处文献墙 `<details>` 折叠)**, `R2-P1-12` (`Ch15,16,17`), `R2-P2-07` (`Ch17 @ 80 s` & `LPC 20`), `R2-P2-10` (`E17-04`) |
| **`B2-S09`** | `chapters{,_en}/18_embodied-av-avatars-gui-agents.md`, `19_clinical-neuro-and-scientific-acoustics.md`, `21_appendix-guide.md`, `22_appendix-advanced-math.md` | **`R2-P0-02` (`Ch19` *Nature* Willett/Metzger 八要素)**, **`R2-P1-16` (`Ch19` 双轨阅读盒 + 4 处文献墙折叠)**, `R2-P1-08` (`Ch21` 速查表), `R2-P1-09` (`Ch21` CLI 映射说明), `R2-P2-08` (`Ch22` $\hat{\kappa}$), `R2-P2-09` (`Ch19_en, 22_en`), `R2-P2-25` (式 `22-2`) |
| **`B2-S10`** | `docs/learning-path.md`, `docs/learning-path-en.md`（及台账源文件 `codes/SOURCES.lock.json`, `reports/snapshots/2026-12.json`, `reports/claim_readings.json`, `reports/paper_readings.tsv` 预备更新） | `R2-P1-17` (`learning-path-en` 补第 7 节 + 双语导学润色), `R2-P1-23` (`2026-12.json` HA 分支 & `rt-cap`), `R2-P2-02` (`Kimi-Audio`), `R2-P2-21` |

*(注：全部 `18` 处陈旧统计数字 `R2-P2-01` 分布在 `README*`, `AGENTS*`, `docs/pdf-reading-check*`, `docs/release-verification.md`, `docs/bilingual-review.md`, `scripts/README*`, `.agents/skills/*/SKILL.md`——因其最终真值取决于 Phase B1 新增单测数与 Phase B3 重排后的最新 PDF 精确页数，统一由主线程在 **Phase B3 第 5 步** 依据实测真值一次性精准回填，杜绝二次漂移！)*

### 6.4 `8` 项新增防回归门禁与单测精确落点表（闭环 `R2-P1-24`）

| 序号 | 原门禁盲区 | 新增检查逻辑与精确目标脚本 | 配套单测文件 |
|---:|---|---|---|
| 1 | 研究手册 `pip` 版本与 `import` 脱节（`HB-07` `0.0.68`） | `scripts/quality_check.py` & `quality_check_en.py`：解析 `research{,_en}/*.md` 代码块，校验跨手册同名包 pin 版本一致（如 `pipecat-ai==1.18.0`）且禁用已淘汰 `0.0.x` / `PipelineRunner` | `tests/test_round2_gate_upgrades.py` |
| 2 | 英文文档十六进制 CJK 码点串伪翻译（`Ch05_en:800`） | `scripts/quality_check_en.py`：新增正则拦截连续 `>=4` 组 4 位大写十六进制 CJK 码点序列 `\b(?:[3-9][0-9A-F]{3}\s+){3,}[3-9][0-9A-F]{3}\b` | `tests/test_round2_gate_upgrades.py` |
| 3 | `<details>` 折叠块内外相邻段落原句重复（`Ch06:78`, `Ch10_en:508`） | `scripts/style_lint.py`：新增硬检查 `duplicate_details_lead`，比对 `<details>` 前后 3 段与内部首段归一化前缀/Jaccard（`>=0.80` 即报错） | `tests/test_round2_gate_upgrades.py` |
| 4 | 章首速查表习题未落在同行指向的小节内（`Ch21:16-18`） | `scripts/quality_check.py` & `quality_check_en.py`：解析速查表行内 `(#sec-X-Y)` 与 `(#eXX-YY)`，校验 `#eXX-YY` 真实宿主 H2 等于 `#sec-X-Y` | `tests/test_round2_gate_upgrades.py` |
| 5 | `docs/*-en.md` 配对文档漏译二级标题（`learning-path-en.md`） | `scripts/quality_check_en.py`：将 H2 标题数量对称检查从 `chapters_en/`、`research_en/` 扩展至全部配对 `docs/*-en.md` | `tests/test_round2_gate_upgrades.py` |
| 6 | 定量/概念图曲线或箭头杆穿字（`fig17, 41, 53, 131`） | `scripts/audit_figure_layout.py`：采样 `Line2D`、`FancyArrowPatch` 与标注框折线段，与非豁免 `Text` 紧致包围盒做线段-矩形相交检测 | `tests/test_round2_gate_upgrades.py` |
| 7 | 离线搜索短缩写子串污染与中文复合词 `0` 命中（`site_search.js`） | `tests/test_site_search_precision.py`：用 Node 实跑断言 `"WER"` 不命中纯 `"answer"` 页、`"MOS"` 首条为 MOS 定义、`"混叠采样"` 与 `"KV-Cache"` 命中 `>0` | `tests/test_site_search_precision.py` |
| 8 | 全仓统计数字（单测数/播放器数/PDF 页数）硬编码陈旧漂移 | `scripts/portable_figure_report_checks.py` + `tests/test_round2_gate_upgrades.py`：动态统计 `def test_*`、DOM `<audio>` 与 `dist/*.pdf` 页数，与 `README*`/`AGENTS*`/`docs/*`/`scripts/README*` 正则对账 | `tests/test_round2_gate_upgrades.py` |
