# 《全模态语言模型教程》（Omni-Language-Model-Tutorial）全仓深度架构与初学者教学审查报告

- **审查基准快照**：Git 分支 `main`，提交 `f02cb94df00752dcea5811ab34e8699cc4d59c54`（工作区仅预存未提交 `M .gitignore` 及未跟踪本地缓存目录 `tmp/`）
- **审查日期**：2026-12-20（执行时间窗：2026-12-19 至 2026-12-20）
- **审查模式**：**全仓严格只读（Read-Only）** + **6 波 × 10 路满额并行子智能体（共 60 轮次独立分片审查，含 4 波实质清查/补盲与 2 波跨槽位独立红队对抗证伪封口）**
- **覆盖范围**：全仓 **`1,157` 个 Git 受控正式项目文件（`git ls-files`）**——含 `25+25` 中英教材章节、`8+8` 中英高级研究手册、`177` 个 `codes/` Python 文件（其中 `81` 个 `core/*.py` = `58` 个核心算法模块 + `23` 个 `__init__.py`）与 `338+4` 道习题、`121` 段受控 WAV 音频（`codes/chapters/ch*/audio/` 下 `112` 段合成机理 WAV + `18` 份清单，`assets/audio/real_voice/` 下 `9` 段真实人声 WAV + `1` 份清单）、`assets/readme/` 下 `18` 个交互实验室与静态导览资产（`6` 个双语单文件 HTML 实验室 + `12` 个导览 HTML/SVG/脚本/文档）、`169+169` 幅中英 PNG 插图、`codes/chapters/*/reports/` 下 `99` 份单图数据 JSON、`47+47` 个双语静态站 HTML、`2` 份千页级双语 PDF、`scripts/` 下 `66` 个自研构建/门禁与模板文件（其中 **`53` 个 `.py` 脚本** + `13` 个配置/模板/文档；另含 `scripts/vendor/mathjax-3.2.2/` 下 `33` 个离线渲染依赖，`scripts/` 受控合计 `99` 个；宿主物理目录含 `1` 个未跟踪 `.DS_Store` 时为 `67` 个非 vendor 文件）、`tests/` 下 `65` 个 Python 文件（`64` 个 `test_*.py` 测试模块 + `1` 个 `__init__.py`）、`17` 份 `docs/` 治理文档、`13` 份 `reports/` 顶层证据与汇总台账、`8` 份 `codes/` 说明文档与 `1` 份 `SOURCES.lock.json`、`.github/workflows/`（`3`）、`.agents/skills/`（`6`）及根目录受控配置（`11`）——外加工作区未跟踪的 `dist/.publication.lock`（`1`）、`.dsh-meow/`（`5`）及 `tmp/` 下 `5,846` 个历史临时文件（`1.50 GiB`）仓库卫生盘点，**正式受控资产有证据覆盖率 100.0%，338/338 幅中英插图 100.0% 逐张多模态肉眼审查**。

## 目录

1. [执行结论（Executive Conclusion）](#1-执行结论executive-conclusion)
2. [按严重度分级的证据化问题总台账（P0 / P1 / P2）](#2-按严重度分级的证据化问题总台账p0--p1--p2)
3. [全资产与逐章记分卡（Full Asset & Chapter Scorecard）](#3-全资产与逐章记分卡full-asset--chapter-scorecard)
4. [面向初学者的目标信息架构与循序渐进学习路径设计](#4-面向初学者的目标信息架构与循序渐进学习路径设计)
5. [可复用的“初学者友好写作宪章”（Beginner Writing Charter）](#5-可复用的初学者友好写作宪章beginner-writing-charter)
6. [分阶段可执行改造路线图（Phase 0 – Phase 5）](#6-分阶段可执行改造路线图phase-0--phase-5)
7. [资源与并行生产策略（Resource & Parallel Production Strategy）](#7-资源与并行生产策略resource--parallel-production-strategy)
8. [覆盖账本与子智能体调度审计日志（Coverage Ledger & Dispatch Log）](#8-覆盖账本与子智能体调度审计日志coverage-ledger--dispatch-log)

## 1. 执行结论（Executive Conclusion）

### 1.1 总体定性：一部“学术工程顶配（9.4/10），但零基础教学阶梯断裂（5.8/10）”的综述型高密度专著

如果以**工业级开源研究专著与学术防伪工程**的标准衡量，本项目在同类大模型开源教材中处于极高水准：全仓 `50` 份中英章节、`16` 本研究手册、`94` 个静态网页与两卷合计 `2,539` 页双语 PDF 实现 **0 死链、0 构建摘要漂移（4/4 Digest 严丝合缝）、251 个外部仓库 100% 锁定 40 位 Commit SHA、1,131 条文献与实验命题 SHA-256 证据可追溯、338 道中英习题与纯 NumPy 零 GPU 代码 JSON 输出 100% 算术闭合、177 个教学 Python 文件 0 全局随机种子污染且参数类型注解覆盖率达 99.6%**。

然而，如果切换到一个**“只会基础 Python 与大学微积分/线性代数、未做过语音识别/音频编解码/强化学习的真正初学者”**视角从 `README.md` 读向第 0～11 章，用户的核心直觉与假设**完全成立，且真实病灶比表面看到的更深**：

> **核心诊断**：本项目目前实质上是一部**“写给已有 1～2 年语音/大模型研究经验工程师的高密度 2025–2026 顶会综述 + 算术核验题库”**，而非一部站在零基础读者鞋子里搭桥铺路的入门教材。初学者看不懂，**不是因为作者不懂或不够用心，而是因为四套底层机制（第 0 章底座截肢、顶会综述塞纸与习题挤压正文、历史调序造成的先用后定义/依赖倒置、以及 `style_lint --strict` 与绝对行号锁的逆向激励）联手消灭了“概念诞生前的直觉铺垫”**。

### 1.2 对用户四大核心假设的客观核验（实证支持 vs 反例校准）

| 用户假设 | 审查裁决 | 实证支持（确凿证据） | 关键反例与修正（防止误判/误伤优秀资产） |
| :--- | :---: | :--- | :--- |
| **假设 1：项目存在大量具体质量问题** | **部分成立（集中于教学层与视觉微碰撞，底层算术极稳）** | 经 6 波交叉核实并剔除假阳性后，共确认 **38 项独立真实问题（4 项 P0、20 项 P1、14 项 P2）**：含 12 处入口过时承诺第 0 章讲流匹配/量化、136 处（68 ZH + 68 EN）HTML `<ol start="2">` 编号断裂、站内搜索不索引教材正文、9 幅中英配图文字粘连/溢框、24 幅机理仿真图缺图面“仿真/示意”标签、`Ch01:196` 漏主语致 `625×` 歧义、`Ch10` 正文算例与 `E10-15` 轨迹参数混接等。 | **重大反例**：代码、数学算术与构建卫生极少出错！全书 `526/526` 个 `\tag` 公式中英 100% 对齐；`Ch00–19` 抽检与全量自动对账的习题最终答案 **0 算术错算**；6 大离线实验室经 Node.js 极端滑块 Fuzzing **0 `NaN/Infinity`**；两卷 PDF `630/630` 书签 100% 有效。 |
| **假设 2：整体结构不清晰、入口迷宫化** | **完全成立** | ① `README.md:11` 首屏一行平铺 8 个同级入口，初学者不知先点 `00_overview`、`00a_quickstart`、`00_math` 还是 `docs/learning-path.md`；② `docs/learning-path.md` 在 Day-1 自测题中直接抛出跨 5 章专业术语；③ 8+8 本高质量研究手册 `HB-00..07` 被深埋在代码子目录 `codes/chapters/ch00/research/`，正文中 7 个主章完全无链接指向对应手册，13 个主章未挂接对应交互实验室。 | **反例校准**：宏观五部曲（Part I 语音表征与编解码 → Part II 核心理解与生成 → Part III 数据对齐与全双工系统 → Part IV 部署评测与空间安全 → Part V 具身与科学前沿 + 附录 A/B/C）的领域版图本身是完整且现代的，无需推翻五部曲骨架。 |
| **假设 3：知识组织不是真正循序渐进** | **完全成立（P0 级病灶）** | ① **指标与许可先用后定义**：11 个核心指标（`WER/RTF/PESQ/MOS/SIM-o/UTMOS` 等）在 `Ch00–13` 未经定义先使用 **310 次**，`L01–L25` 许可证代号在 `Ch05–13` 先使用 **58 次**，直到 `Ch14` 才定义；② **历史章号对调引发 P0 依赖倒置**：`Ch10 §10.5.1`（`L810`）明写“`[第 11 章]` 将从状态机角度系统剖析全双工对话五态”，却当场推导依赖五态机与打断物理量的 `DuplexPO` 与 `FCDR`；③ **`Ch10` 零 RL 铺垫直接上顶会变体**：全文 `0` 次解释 MDP、仅 `L478` 1 次提重要性采样比率、11 次把推导外包给附录 C `§22.1`，却连续轰炸 `GRPO/GSPO/DiffRO/DuplexPO/DAPO/SAPO/CISPO`。 | **反例校准**：单章内部的局部微阶梯有不少精品——例如 `Ch02` 用 10 秒音频贯穿帧率转换、`Ch04` 用 $T_a=4, Q=4$ 网格手算 Delay Pattern、`Ch06:37-39` 用 30 秒 1D 直线流热身、`Ch11:7-22` 用“对讲机 vs 电话”切入全双工、`Ch13` 用厨房备菜比喻 Prefill/Decode Roofline。 |
| **假设 4：不是给初学者写的，背后与篇幅不够、解释太压缩、没站在初学者视角高度相关** | **完全成立且直击靶心（但不是“文件总字节太短”，而是“纯解释散文被严重挤占与切碎”）** | ① 全书 25 章中文总长虽达 `3.09 MiB / 30,027 行`，但折叠习题区占去 **`13,504 行（45.0%）`**，剩下 `16,523 行` 正文还要塞入 **`823` 篇唯一 arXiv 论文**！② 最致命的第 0 章 `00_math-foundations.md` 仅 `51.39 KB`（距 `235 KB` 上限空余 **`183.61 KB`**！），扣除 `45.2%` 习题行和 `158` 行公式后，**纯独立解释散文仅剩 `44` 行（`1,891` 个汉字）**！`§0.2.4` 仅用 `15` 行讲完缩放点积注意力、方差证明、因果掩码、交叉注意力、$O(T^2)$ Prefill、KV Cache 与 GQA，初学者在第一关即被劝退。 | **关键洞察**：“增加篇幅”绝不能平均用力！`Ch05`（`158.7 KB`，`105` 篇论文）和 `Ch10`（`170.8 KB`，`75` 篇论文）已经很长，它们需要的是**“减文献点名密度、增直觉过渡散文”**；而真正急需**大幅扩写篇幅（2.5×～3×）**的是仅 `51.4 KB` 且拥有 **0 条证据行号锁**的第 0 章 `00_math-foundations.md`！ |

### 1.3 剥离表象后的四大最深层根因（Root-Cause Forensics）

1. **根因一：2026-12 重构对第 0 章执行了“过度截肢”，且未清理全仓入口契约**
   对比 2026-12-09 历史快照（`0b8a421`，第 0 章 `170,416 B / 1,575 行`）与当前真源（`f02cb94`，`52,628 B / 573 行`）：作者为了将关卡 2a/2b（RVQ/FSQ、CTC、Delay Pattern、OT-CFM）就地分散到第 3～6 章，不仅切走了关卡 2a/2b，**还顺手把留在第 0 章的关卡 1A/1B 正文砍掉了 43%～75%**（例如 `§0.2.4` 从 82 行/6,253 字砍到 **15 行正文**，删掉了 $2\times 2$ 因果注意力逐格手算示范和 GQA 显存对照表，但章末 `E00-08` 仍在考 $2\times 2$ 因果注意力手算；`§0.2.3` 从 76 行砍到 27 行，章末 `E00-07` 仍在考 10 层 SEANet 感受野）。更糟的是，`README.md:9,90`、`README_EN.md:11,96`、`site/index.html:968,1567`、`Ch13:9`、`Ch16:11` 等 12 处仍残留“第 0 章四级数学阶梯覆盖量化与流匹配”的旧承诺，造成新人按图索骥时扑空。
2. **根因二：“顶会综述完整性焦虑”压倒了“最小认知负荷原则（Cognitive Load Theory）”**
   为了追求 2025–2026 文献全覆盖，正文大量段落退化为“一句话点名一个模型 + 括号塞 arXiv 号与参数”的文献墙（最极端如 `Ch03 §3.3.2 L459-464` 在 **6 行正文塞入 16 个分词器**；`Ch05` 在 `731` 行正文塞入 **`105` 篇 arXiv 论文**，每 7 行就跳出一篇新论文；`Ch05 §5.4.2 L664-677` 用 **14 行扫过 4 代说话人日志**）。熟练研究者读起来觉得“信息量爆炸、检索极爽”，但零基础读者缺乏挂载这些名字的概念挂钩（Schema），工作记忆瞬间溢出。
3. **根因三：CI 门禁 `style_lint.py --strict` 与 `1,131` 条绝对行号锁形成了惩罚“耐心教学”的逆向激励**
   - `scripts/style_lint.py:181-186` 设定 `PROSE_CHAR_LIMIT = 350`（中文单段上限 350 字）、`EN_PROSE_WORD_LIMIT = 100`（英文单段上限 100 词）、`PAREN_CHAR_LIMIT = 60`（括号上限 60 字），而 `scripts/run_portable_ci.py:106-107` 以 `--strict` 运行，将所有软提示升级为 **CI 硬失败**。为了过 CI，英文版 **`44.7%`（`1,224/2,740`）的段落被切碎到不足 35 个词**，原本需要“提出直觉 → 展开类比 → 衔接公式”的连贯教学段落被迫腰斩成断续短句，括号内也无法展开“（即把每秒 16,000 个采样点压成 12.5 个离散帧……）”的通俗同位语解释。
   - `reports/paper_readings.tsv`（863 条）、`catalog_readings.tsv`（176 条）、`claim_readings.json`（92 条）共 **`1,131` 条记录锁死了 Markdown 源文件的绝对起止行号 `START-END` 与 SHA-256**（如 `Ch05` 90 条、`Ch03` 67 条、`Ch08` 67 条、`Ch07` 65 条、`Ch17` 64 条、`HB-06` 262 条）。一旦作者想在某章开头为初学者补写 50 行铺垫，下方所有证据行号全部错位报错——久而久之，维护者本能地回避在章节前中部插入教学散文。
4. **根因四：代码练习“重自动化回归验证、轻学习者亲手建构”**
   全仓 `338+4` 道练习代码全部以完整参考解函数形式封装以供 `unittest` 秒级校验，**`0` 个学生填空骨架（TODO Stub）**，且 `20` 个章节练习 CLI 中 `16` 个不支持命令行自定义超参扫描、`18` 个音频生成脚本中 `16` 个不支持 `--lang` 且不暴露 `--q-max`/`--sr` 改参试听开关。初学者只能“运行命令看标准答案滚屏”，失去了“改一行公式/改一个码本数 → 听声音变化/看报错修正”的主动学习闭环。

### 1.4 架构师红线：明确“不该做什么（What NOT to Do）”的七条禁令

在动手改造前，必须先立下七条**防破坏禁令**（均经第 5–6 波红队破坏性压力测试实证）：

1. **严禁把第 14 章（评测、基准与选型许可）整章硬搬到第 1～2 章**：`RT-S04` 实证表明，`Ch14` 中 `§14.1` 基准污染审计、`§14.4` 七赛道前沿榜单、`§14.6` 帕累托选型决策树与 `§14.7` Bradley-Terry / $\mathrm{FAD}_\infty$ 深度依赖 `Ch02–13` 的全部架构细节，整章前移会制造比现在严重数倍的反向前向引用。**正确解法**：仅从 `§14.3.4` 与 `§14.5.2` 提炼 1 页《全书 11 项核心度量衡体感刻度与 4 类许可风险原型速查卡》植入 `Ch01`（约 45 行），`Ch14` 原位保留。
2. **严禁盲目物理对调 `10_*` 与 `11_*` 文件名，或把 25 章拆碎成 30+ 个物理文件**：`RT-S10` 与 `RT2-S02` 实测证明，物理对调 `Ch10 <-> Ch11` 仅在 83 个 Markdown 文件中就需修改 **`1,024` 处**引用，还会直接引爆 `tests/test_toolchain_and_manifest.py:54`（硬锁 `len == 25`）、`tests/test_edition_contracts.py:21-36`（硬锁 25 章 `DISPLAY_COUNTS`）、`tests/test_publication_regressions.py:375-387`（硬锁 `["ch09","ch10","ch11","ch12","ch13","ch14"]` 与文件名）等 **15 个契约测试文件**并导致已发布 GitHub Pages URL 404。**正确解法**：采用**方案 α（零改章号解耦）**——在 `Ch10 §10.5.1` 顶部植入 15 行“全双工五态与打断物理量自包含微桥”，并在 `00_overview.md` / `docs/learning-path.md` 明确推荐初学者按 **`Ch09 → Ch11（全双工对话）→ Ch10（SFT 与音频 RL）→ Ch12`** 顺序阅读！同理，`00_math-foundations.md` 有 `183.6 KB` 巨大余量且 `0` 条证据锁，**应原地扩写而非拆分为 `00a/00b`**（`00a` 已被 `00a_quickstart.md` 占用）。
3. **严禁把 `fig78` 与 `fig164` 中的 `Avatar Forcing (~500 ms)` 与 `AvatarForcing (480+34 ms)` 当作“重复数据点”删除其一**：`RT-S07` 溯源证实，前者是 KAIST Ki et al. (`arXiv:2601.00664`, CVPR 2026)，后者是浙大/快手 Cui et al. (`arXiv:2603.14331`)，`Ch18 §18.2.3 L288-302` 专门做了同名双论文严格消歧！只需在图面标签追加 `(2601)` 与 `(2603)` 即可。
4. **严禁废弃 SHA-256 证据台账或 40 位 Commit 锁定体系**：学术防伪是本项目的护城河。问题不在“有证据锁”，而在“用脆弱的绝对行号人工维护”。只需编写 `scripts/relocate_evidence_lines.py` 凭 `reading_sha256` 自动滑动重定位行号（长期迁往 `section_anchor + snippet_sha256`），即可兼得“100% 防伪”与“自由扩写教学散文”。
5. **严禁直接把 `codes/chapters/chXX/core/*.py` 改成未实现的 `NotImplementedError`**：这会令 `tests/` 下全套 `64` 个 `test_*.py` 自动化测试模块（连同 `__init__.py` 共 `65` 个文件）瞬间崩溃。必须采用**旁路双模脚手架**（保留 `core/` 参考解默认 `ref` 模式全绿，新增 `student/` 填空模板由 `cli_runner.py --mode student --check-student` 驱动）。
6. **严禁删除现有的 3 层 `<details>` 折叠提示/答案或砍掉标杆级手算段落**：`Ch02` CIF、`Ch03` FSQ/STE/声调坍塌、`Ch04` Delay Pattern/TMRoPE、`Ch09` Emilia 漏斗、`Ch11` Schmitt 回滞、`Ch14` 病态榜单找茬、`Ch15` 4 箭头 MVDR 是全书最宝贵的教学资产，扩写时必须 100% 保留。
7. **严禁给静态站或交互实验室引入外部 CDN、在线字体或后端搜索服务**：离线双击即用（0 CDN）是现有 6 个实验室与静态站的满分亮点，升级站内全文检索必须采用纯静态懒加载 JSON 索引（实测中英裸文本各仅 `~2.33 MiB`，gzip 后 `<0.8 MiB`）。

## 2. 按严重度分级的证据化问题总台账（P0 / P1 / P2）

> **定级标准**：
> - **P0（4 项）**：直接导致零基础读者在主干必读路径上认知断崖卡死、概念循环依赖悬空，或由门禁机制系统性阻断教学扩写的**根源级架构/教学缺陷**。
> - **P1（20 项）**：造成明确事实/主语误导、跨章先用后定义、HTML 列表大面积断裂、站内检索失效、中英配图文字粘连碰撞、认识论边界模糊或动手实验闭环缺失的**重要质量缺陷**。
> - **P2（14 项）**：局部排版微瑕、旧章号内部函数命名残余、双语中间步骤详略微差或本地临时目录卫生等**打磨级缺陷**。

### 2.1 P0 级核心阻断问题（4 项）

#### `ISS-P0-01`｜[视角 B / C] 第 0 章数学与信号底座被过度截肢，纯独立教学散文仅剩 44 行，与章末高阶习题形成断崖
- **精确位置与原句短引**：
  - `chapters/00_math-foundations.md:1-573`（`52,628 B / 51.39 KB`，正文 `314` 行、习题 `259` 行占 `45.2%`，剥离公式/表格/列表后**纯独立散文仅 `44` 行 / `1,891` 汉字**；英文版 `chapters_en/00_math-foundations.md:1-551` 纯独立散文仅 `39` 行）。
  - `chapters/00_math-foundations.md:100`：`"由定积分算得噪声功率 $\sigma_e^2 = \int_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2}\frac{e^2}{\Delta_{\mathrm{pcm}}}\,\mathrm{d}e = \dots = \frac{\Delta_{\mathrm{pcm}}^2}{12}$"`（单行跳步无均匀分布方差铺垫）。
  - `chapters/00_math-foundations.md:174`（EN `L162`）：`"非负性 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) \ge 0$ 由吉布斯不等式与 $\ln u \le u - 1$ 证得"`（一句话带过核心不等式）。
  - `chapters/00_math-foundations.md:242-267` vs `L519`（`§0.2.3` 仅递推 `wav2vec 2.0`，未展示 SEANet 膨胀卷积逐层递推，但 `L519` `E00-07` 直接考核 `"Mimi 编解码器进入注意力前的 25 Hz 十层 SEANet 真实感受野"`）。
  - `chapters/00_math-foundations.md:269-283`（EN `L251-265`）vs `L547`（`§0.2.4` 正文仅 **15 行**，一口气塞入缩放点积注意力、$\sqrt{d_k}$ 方差归一化、因果掩码、交叉注意力、Prefill $O(T^2)$、KV Cache 与 GQA，删去了历史版 $2\times 2$ 逐格手算示范，但 `L547` `E00-08` 直接要求 `"非对称 2×2 因果缩放点积注意力手算与 1D RoPE 相对位移不变性检验"`）。
- **受影响读者画像**：无语音信号处理或 Transformer 手算经验的零基础入门读者（全书目标受众第一群体）。
- **学习后果**：在全书“第一公里”即遭遇从精炼公式提纲到综合架构手算题的巨大落差，产生“连第 0 章预备知识都看不懂”的挫败感而放弃。
- **最深根因**：2026-12 拆章迁移关卡 2a/2b 时误砍了关卡 1A/1B 的教学散文与手算例，浪费了该文件高达 `183.61 KB` 的字节预算余量。
- **具体修复方案**：保持 `00_math-foundations.md` 文件名与现有 `#sec-0-1`/`#sec-0-2` 锚点不变（该文件拥有 **0 条**证据行号锁，原地扩写零风险），将篇幅从 `51.4 KB` 原地扩充至 **`135–155 KB`**：① 为 `§0.1.2` 补齐均匀量化误差分布图示直觉与 3 步积分推导；② 为 `§0.1.4` 补齐 $\ln u \le u-1$ 切线几何直觉与 3 类离散分布 KL 手算表；③ 为 `§0.2.3` 补齐 3 层因果空洞卷积网格手算过渡到 SEANet；④ 将 `§0.2.4` 扩写为独立详尽小节（恢复完整 $2\times 2$ 因果注意力逐元素矩阵乘法手算、KV Cache 增量复用步进图及 MHA/GQA/MQA 显存字节对照小账本）；⑤ 新增 `§0.2.6` 最小序列决策（MDP 状态/动作/回报）与重要性采样（Off-policy 权重修正）1 页直觉预备桥，为 `Ch07/Ch10` 铺路。
- **工作量**：`L`（约 4–5 人日，含双语同步）｜**前置依赖**：`ISS-P0-04`（先解绑 `style_lint --strict` 350 字硬阻断）｜**验收标准**：`00_math` 纯解释散文行数 `>= 260` 行；零基础测试读者仅凭正文示范即可独立完成 `E00-01..08`；`quality_check{,_en}.py` 与 `test_edition_contracts.py`（同步更新 `DISPLAY_COUNTS[2]`）100% 通过。

#### `ISS-P0-02`｜[视角 A / B] 第 10 章（SFT/音频 RL）与第 11 章（全双工对话）存在 P0 级依赖倒置，且第 10 章缺失零基础 RL/MDP/IS 入门阶梯
- **精确位置与原句短引**：
  - `chapters/10_sft-preference-and-audio-rl.md:808-814`（EN `L778-782`）：`"### 10.5.1 DuplexPO 与动态关键窗口上的 FCDR 解耦"` 紧接 `"[第 11 章](11_full-duplex-dialogue.md) 将从状态机角度系统剖析全双工对话五态与打断退让难题"`，随即在未定义五态机、TRP（话轮转换点）、Backchannel 与 Barge-in 的情况下推导 `DuplexPO` 与四元组指标 `FCDR`（`L818-865`，式 `10-21`/`10-22`），且引用配图文件名仍残留旧章号 `../figures/fig56_ch11_grpo_zero_variance_collapse.png`（`L546`）、`fig57_ch11_*`（`L710`）、`fig58_ch11_duplexpo_fcdr_pareto.png`（`L865`）。
  - `chapters/10_sft-preference-and-audio-rl.md` 全文 `1,727` 行：`MDP / 马尔可夫决策` 命中 **`0` 次**；`重要性采样` 仅在 `L478` 裸抛 1 次（`"记 token 重要性采样比率 $\rho_{j,t}(\theta) = \dots$"`，未解释为何旧策略采样需乘密度比）；将核心证明 **11 次**外包给附录 C `§22.1`（`L5,10,324,484,610,689,794,1041,1044,1534,1717`），却密集引入 `GRPO(65x) / GSPO(42x) / DiffRO(24x) / DuplexPO(21x) / DAPO(17x) / SAPO(11x) / CISPO(11x)`。
  - 同时 `chapters/07_audio-understanding-reasoning.md:372,466,481` 在第 7 章提前黑箱调用 `RLVR / GRPO / MGRD`。
- **受影响读者画像**：熟悉监督学习交叉熵损失、但未系统修读过强化学习（RL）的机器学习/语音初学者。
- **学习后果**：读到 `Ch10 §10.4` 时不知 $\rho_{j,t}$ 与 `clip` 为何存在；读到 `§10.5.1` 时面对尚未学到的全双工起音误差 $e$、拖尾帧 $n_{\mathrm{tail}}$、回馈 `bc` 完全一头雾水。
- **最深根因**：历史重排将“全双工对话”从第 10 章后移至第 11 章、将“偏好对齐与 RL”前移至第 10 章，却把耦合全双工与 RL 的 `DuplexPO` 留在了第 10 章；同时高估了读者对 PPO/重要性采样的先验储备。
- **具体修复方案（推荐方案 α：零改章号解耦，避免方案 β 触动 `1,024+` 处引用与 15 个契约测试）**：
  1. 在 `Ch10 §10.3`（`L255` 朴素 REINFORCE 段后）增补 **25 行《零基础 RL 三问微桥》**：用“拿昨天的错题本估今天的梯度”讲透 Off-policy 重要性采样比率 $\rho=\pi_\theta/\pi_{\mathrm{old}}$、近端裁剪 `clip` 防策略崩盘、以及组内标准化采用总体标准差（`ddof=0`）；
  2. 在 `Ch10 §10.5.1` 开头增补 **15 行《全双工五态与打断四物理量最小自包含卡片》**（图示静默/倾听/思考/说话/重叠打断，定义 $e, n_{\mathrm{tail}}, \mathrm{bc}, \mathrm{reg}$），并在标题旁醒目提示：`"[建议阅读顺序：零全双工基础读者可先读第 11 章 §11.1–§11.4，再回读本节]"`；
  3. 在 `00_overview.md` 与 `docs/learning-path.md` 将标准推荐学习顺序更新为 **`Ch09 → Ch11（全双工基础）→ Ch10（SFT 与音频 RL）→ Ch12（Voice Agent）`**（`RT-S01` 已验证 `Ch11` 对 `Ch10` 零公式/零习题依赖，`Ch12` 对 `Ch10` 零引用，完全无环！）。
- **工作量**：`M`（2–3 人日）｜**前置依赖**：`ISS-P0-04`｜**验收标准**：不翻阅 `Ch11` 或附录 C 即可在 `Ch10` 内读懂 $\rho_{j,t}$ 与 `FCDR` 四个分项物理定义；双语校验全绿。

#### `ISS-P0-03`｜[视角 C / B] 核心主干章（尤以 Ch05 / Ch03 / Ch07 / Ch08 为甚）陷入“顶会综述点名墙 + 近半篇幅折叠习题”的失衡结构，严重挤压教学解释深度
- **精确位置与量化证据**：
  - 全书 25 章中文总行数 `30,027` 行中，习题区占去 **`13,504` 行（`45.0%`）**（其中 `Ch18` 55.9%、`Ch19` 52.4%、`Ch11` 51.8%、`Ch13` 50.4%、`Ch05` 49.7%、`Ch08` 49.7%），仅剩 `16,523` 行正文承载 **`823` 篇去重 arXiv 论文（`1,144` 篇次）**！
  - **`chapters/05_asr-translation-speaker.md`**（`158.73 KB`，正文仅 `731` 行却塞入 **`105` 篇唯一 arXiv 论文 = `14.36` 篇/百行正文**，全书最高）：单章强行打包 CTC + RNN-T + TDT + AED/Whisper + LLM-ASR + 流式端点/稳定器/ITN + 新并入的 `§5.2.5` 多语种语码转换（`L452-481`，30 行 11 篇 arXiv）+ S2ST 同传 + 声纹 + `§5.4.2` 四代说话人日志（`L664-677`，仅 **14 行内容扫过 EEND/PIT → 局部幂集 → Sortformer → DiarizationLM/SpeakerLM 四代架构 + 9 篇论文**）+ SOT。
  - **`chapters/03_neural-codecs-tokenizers.md:455-464`**（`74` 篇 arXiv = `9.99` 篇/百行）：`§3.3.2` 在 `L459-464` **仅 6 个非空行内连续堆砌 16 个模型/分词器名**（Mimi, Qwen-TTS-Tokenizer-12Hz, MOSS-Audio-Tokenizer, LongCat-Audio-Codec, Higgs Audio v2, XY-Tokenizer, FireRedTTS-2, S3Tokenizer, GLM-4-Voice, Kimi-Audio, X-Codec 2.0, DualCodec, BiCodec, SemantiCodec, MingTok-Audio, DashengTokenizer）；且 `§3.1 L180-185` 双 Householder 反射旋转技巧缺少二维平面“两次镜面反射合成一次旋转”的几何图示铺垫。
  - **`chapters/07_audio-understanding-reasoning.md`**（`87` 篇 arXiv = `11.69` 篇/百行）与 **`chapters/08_music-sfx-av-generation.md`**（`71` 篇 arXiv = `10.32` 篇/百行）同样存在局部“每段罗列 5～8 篇新论文”的文献目录化现象。
- **受影响读者画像**：希望真正搞懂每一种核心算法机制（而非背诵 2025–2026 模型榜单）的初学者与进阶学习者。
- **学习后果**：注意力被海量非主干模型名切碎，分不清哪些是“必须手推掌握的基石机制（如 CTC 折叠、RVQ/FSQ、Delay Pattern）”，哪些只是“同一路线下的工程变体”。
- **最深根因**：试图在同一段落内同时完成“零基础教科书推导”与“2026 全景文献综述”两件互斥任务，未充分利用三层架构中的 Layer-3 研究手册（`HB-01/02/06`）承接长尾文献。
- **具体修复方案（“综述下沉入表/入册，正文腾笼换鸟补直觉”）**：
  1. 立下硬规矩：**任一教学小节正文散文中最多点名讲解 `2–3` 个最具代表性的标杆模型**；其余同流派模型统一迁入该节末尾的折叠块 `<details><summary>📚 扩展流派与 2025–2026 代表模型索引（选读）</summary>...</details>` 或下沉至 `HB-01` / `HB-02` / `HB-06`（同步运行证据行号重定位器，零丢失 arXiv 覆盖率！）；
  2. 为 `Ch05` 增设章首《双轨阅读地图》（零基础首遍必读仅 `§5.1 CTC/RNN-T/AED/LLM-ASR` + `§5.2.1–5.2.2 流式基础`，将 `§5.2.5 语码转换`、`§5.3 同传`、`§5.4.2–5.4.3 说话人日志/SOT` 明确标为第二遍专题轨，并为 `§5.4.2` 补齐 4 秒双人重叠帧矩阵手算展开）；
  3. 为 `Ch03 §3.1 L180` 补齐 2D 平面双镜面反射几何直觉说明，将 `§3.3.2 L459-464` 的 16 个分词器拆成“四大流派核心权衡表 + 折叠扩展名录”。
- **工作量**：`XL`（8–10 人日）｜**前置依赖**：`ISS-P0-04`｜**验收标准**：正文散文单段模型点名 `<= 3` 个；所有核心机制在抛出文献变体前均有完整直觉解释与小数字例；`235 KB` 软上限零突破。

#### `ISS-P0-04`｜[视角 H] CI 严格风格门禁（350 字/100 词/60 字括号硬红线）与 1,131 条绝对行号证据锁形成“反初学者写作”的工程枷锁
- **精确位置与原句短引**：
  - `scripts/style_lint.py:181-186, 504`：`PROSE_CHAR_LIMIT = 350`、`EN_PROSE_WORD_LIMIT = 100`、`EN_SINGLE_SENTENCE_WORD_LIMIT = 75`、`PAREN_CHAR_LIMIT = 60`；`L504`：`return 1 if (hard_total > 0 or (args.strict and soft_total > 0)) else 0`。
  - `scripts/run_portable_ci.py:106-107`：`("Style Lint ZH (Strict)", [PYTHON, "scripts/style_lint.py", "--strict"])` 与 `("Style Lint EN (Strict)", [PYTHON, "scripts/style_lint.py", "--strict", "--en"])`——将所有软告警全部升格为 CI 阻断错误，直接导致英文版 `1,224 / 2,740`（**`44.7%`**）的段落不足 35 词！
  - 绝对行号锁读写链路：`reports/paper_readings.tsv`（`863` 条，`scripts/paper_readings.py:14`）、`reports/catalog_readings.tsv`（`176` 条，`scripts/review_benchmark_cells.py:32`）、`reports/claim_readings.json`（`92` 条，`scripts/review_evidence.py:369`），以及 `.agents/skills/omni-chapter-evidence-sync/SKILL.md:27-41`。合计 **`1,131` 条绝对行号 `START-END` + `reading_sha256` 锁定**。
  - 硬编码公式计数锁：`tests/test_edition_contracts.py:21-36`（`DISPLAY_COUNTS` 硬编码全部 25 章 `(tagged, untagged)` 元组）与习题总数锁 `tests/test_exercise_numeric_checks.py:23` / `tests/test_revision_review.py:52`（硬锁 `342`）。
- **受影响读者画像**：全体维护者与间接承受碎片化行文的全体初学者。
- **学习后果**：维护者不敢在章节前中部插入教学铺垫、不敢在括号里写通俗解释、不敢写一段完整的层层递进推理，任何教学改进都面临极高门禁摩擦。
- **最深根因**：把“防止 AI 生成无标点大段文献垃圾墙”的启发式软指标一刀切设为 CI 硬门禁，且用物理行号而非语义锚点绑定学术证据。
- **具体修复方案（零破坏门禁手术）**：
  1. **解耦硬红线与软编辑建议**：`RT-S10` 已核实 `tests/test_toolchain_and_manifest.py:29-90` **完全未锁死 350 字/100 词/60 字软阈值**！修改 `scripts/style_lint.py` 与 `run_portable_ci.py:106-107`：保持违禁 arXiv、废弃缩写、占位符、TeX 中文标点、`250 KB` 上限与 `N1–N8` 符号规范为 **CI 硬失败**；将单段上限放宽至 **`ZH 600 字 / EN 180 词 / 括号 120 字`** 且仅对“同一段含 `>=3` 个 arXiv 号的文献堆砌段”触发软告警（不再阻断普通教学解释段落）！同步适配 `tests/test_skills_and_layout_guards.py:348`。
  2. **上线证据行号自动重定位器 `scripts/relocate_evidence_lines.py`**：利用现有的 `reading_sha256` / `claim` 关键句指纹，在章节扩写后一键扫描目标文件自动更新 `START-END` 行号（仅当被锁定引文自身数字/语义发生实质篡改时才报警人工复核）；二期平滑升级为 `section_anchor + normalized_snippet_sha256`。
  3. 为 `tests/test_edition_contracts.py` 提供 `--sync-counts` 显式维护辅助说明（在合法增补教学公式且中英 `ZH == EN` 对称时一键更新契约表）。
- **工作量**：`S–M`（1.5–2 人日）｜**前置依赖**：无（**必须作为全项目改造的第一步 Phase 0 执行！**）｜**验收标准**：在任意章节顶部模拟插入 100 行初学者铺垫后，运行 `relocate_evidence_lines.py` + `run_portable_ci.py` 全绿通过，且篡改任一论文实测数字仍 100% 触发红灯拦截。

### 2.2 P1 级重要质量缺陷（20 项）

| ID | 类别 | 精确文件路径、行号 / 图号与原句短引 | 受影响读者与学习后果 | 最深根因与具体修复方案 | 工作量 / 依赖 / 验收标准 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`ISS-P1-01`** | A / D | 全仓 **12 处**残留“第 0 章讲授四级数学/量化/流匹配”过时承诺：<br>① `README.md:9`（`"第 0 章线性补齐……量化与流匹配底座"`）与 `L90`（`"关卡 2a/2b（量化、CTC、延迟模式与流匹配）"`）；<br>② `README_EN.md:11, 96`（`"linear four-gate math ladder...quantization, and flow matching"`）；<br>③ `chapters/00_overview.md:374` & `chapters_en/00_overview.md:378`（`"准备学第 3 章时再读关卡 2a"`）；<br>④ `site/index.html:968, 1567`（`"第 0 章四级数学阶梯"` / `"00 四级数学"`）& `site_en/index.html:974, 1570`（`"Ch 0 · 4-Gate Math Ladder"`）；<br>⑤ `chapters/13_streaming-serving-edge.md:9`（EN `L15`）& `chapters/16_continuous-and-diffusion-audio-lm.md:11`（EN `L13`）（前置框误把 `"OT-CFM 直线流 / 连续流匹配"` 归口第 0 章）。 | 初学者按首页与前置框去第 0 章找“量化、CTC、流匹配”，翻遍全章找不到，怀疑拿到残缺版本。 | **根因**：关卡 2a/2b 迁往第 3–6 章后未全仓清理入口文案与静态首页模板。<br>**修复**：统一改为“第 0 章夯实关卡 1A–1B（采样、STFT/Mel、卷积感受野、注意力/KV/RoPE）；关卡 2a–2b（量化、CTC、Delay Pattern、流匹配）在第 3–6 章就地推导”；`Ch13/Ch16` 前置框改链 `[第 6 章 §6.2](06_tts-speech-generation.md#sec-6-2)`，并重跑 `build_site{,_en}.py`。 | **工作量**：`S`<br>**依赖**：无<br>**验收**：全仓 grep `四级数学\|4-Gate Math\|Chapter 0.*flow matching` 为 `0` 误导命中。 |
| **`ISS-P1-02`** | A / B | `Ch00–Ch13` 正文中 **11 个核心评测指标未定义先使用 `310` 次**（`WER=101, RTF=84, PESQ=26, MOS=20, SIM-o=20, UTMOS=16, CER=15, FAD=9, FCDR=8, SIM-r=6, STOI=5`），**`L01–L25` 许可证代号未定义先使用 `58` 次**（`Ch08=25, Ch06=15, Ch13=11, Ch05=3, Ch07=2, Ch09=2`），直至 `chapters/14_evaluation-benchmarks-selection.md`（`§14.3.4` / `§14.5.2`）才首次系统定义。 | 初学者在第 1～8 章反复撞见 `UTMOS 4.2`、`PESQ 3.1`、`SIM-o`、`FAD` 和神秘代号 `L04 / L17`，不知数值高低好坏与商用红线。 | **根因**：严格单章归口（`AGENTS.md` 反抢跑规则）把“全书通用度量衡单位”也推迟到了第 14 章。<br>**修复**：**切勿搬动整章 Ch14**；在 `Ch01` 末尾新增 1 页《全书 11 项基础度量衡体感尺与 L01–L25 四大许可风险原型速查卡》（指向 `Ch14` 深度审计），并在 `Ch05–13` 各章首次出现 `Lxx` 处加 1 行超链接提示。 | **工作量**：`S`<br>**依赖**：`ISS-P0-04`<br>**验收**：第 1 章起即可查明全部 11 项指标方向/量纲与 `L01–L25` 含义。 |
| **`ISS-P1-03`** | G / D | `site/*.html` 与 `site_en/*.html` 对称出现 **`68 + 68 = 136` 处 `<ol start="2">` 有序列表编号断裂**（分布于 13 个页面：`15_*.html` 17 处、`12_*.html` 15 处、`11_*.html` 12 处、`09_*.html` 8 处、`20_*.html` 5 处、`07_*.html` 3 处、`05_*.html` 2 处，以及 `10/13/14/16/17/21` 各 1 处；其中 `46` 处在 `<details>` 习题折叠块内导致 `✅ 最终答案` 直接从 `2.` 开始编号，`22` 处在正文顶格 `$$` 公式块后，如 `chapters/05_asr-translation-speaker.md:559-561`、`21_appendix-guide.md:190-196`）。 | 网页端阅读正文推导步骤和习题答案时，频繁看到没有 `1.` 直接跳出 `2.` 的残缺编号，观感像排版损坏或漏段。 | **根因**：① 习题从 2 层批量拆分为 3 层 `<details>` 时切断了跨折叠块的 `1. / 2.` 列表；② `scripts/build_markdown_helpers.py:24` 启用 `sane_lists`，顶格未缩进 `$$` 块强制闭合前一个 `<ol>`。<br>**修复**：`<details>` 内独立成段条目改为无序 `-` 或从 `1.` 重新编号；正文含 `$$` 的步骤项将公式缩进 4 空格或改用 `**步骤 1：...**` 加粗段首，随后运行行号重定位器与站点重建。 | **工作量**：`M`<br>**依赖**：`ISS-P0-04`<br>**验收**：`grep -rn '<ol start="2"' site/ site_en/` 返回 **`0`**（确需续号的极个别列表除外）。 |
| **`ISS-P1-04`** | G / A | 静态站搜索 `scripts/evidence_search.py:18-38`（模板 `scripts/evidence_search.html`）**仅索引 4 类内部学术质检台账**（`claim_readings.json`、`paper_readings.tsv`、`catalog_readings.tsv`、`matrix`），**完全未索引 25 章教材正文、公式、术语表或 338 道习题**。 | 初学者在网页搜索 `"KV Cache"`、`"FSQ"`、`"Delay Pattern"` 或 `"混叠"` 时，搜出的是内部审计 TSV 记录而非对应教学章节。 | **根因**：把面向审稿人的“证据防伪检索页”直接当成了面向读者的站内搜索。<br>**修复**：在 `build_site{,_en}.py` 构建期生成纯静态懒加载章节/小节/术语/习题索引 `search_index_{zh,en}.json`（`RT-S10` 实测剥离代码后裸文本仅 `2.33 MiB`，gzip `<0.8 MiB`），前端搜索页升级为默认“📖 教材正文/术语/习题”Tab + 可切换“🔍 论文证据库”Tab。 | **工作量**：`M`<br>**依赖**：无<br>**验收**：离线/静态托管下搜索任意核心概念均首选返回对应章节 `#sec-*` 直达链接。 |
| **`ISS-P1-05`** | D / G | `chapters/01_problem-definition.md:196` 中文版漏掉主语造成 **64 倍算术对象误读**：紧接 `"压至 12.5 Hz（7,500 步）严格缩小 64× 至 921.6 GFLOPs；"` 后直接写 `"相较 4 tok/s 文本仍高出 625×"`（对比英文版 `chapters_en/01_problem-definition.md:200` 正确写出 `"compared against 4 tok/s text, 100 Hz Mel remains 625× costlier"`）。 | 细心手算的初学者会算得 $(12.5/4)^2 = 9.77\times \ne 625\times$，误以为公式 `(1-6)` 平方律自己理解错了（实际 `625×` 指 $(100/4)^2$）。 | **根因**：中文压缩句式时误省了转换后的新主语 `"100 Hz 梅尔谱"`。<br>**修复**：将 `chapters/01_problem-definition.md:196` 分号后改为 `"而 100 Hz 梅尔谱相较 4 tok/s 文本则高出 **$625\times$**（即 12.5 Hz 仍高出约 $9.8\times$）。"` | **工作量**：`S`<br>**依赖**：`ISS-P0-04`<br>**验收**：中英主语与倍率完全对齐无歧义。 |
| **`ISS-P1-06`** | B / D | `chapters/10_sft-preference-and-audio-rl.md:818-869` vs `L1575-1599`（及英文版 `chapters_en/10_*.md:786-828` vs `L1533-1563`）**两套 FCDR 轨迹参数与叙述顺序混接**：正文 `L818-826` 使用 12-token 轨迹 `e=[0,2,4,7], tail=[0,1,3,6]` 算出优势 `[+1.1902, +0.5871, -0.3145, -1.4628]`（且先给数字后在 `L831` 给公式 `10-21`），紧接着 `L841` 写 `"（退让后恢复起音，即 E10-15 设定）"`、`L858` 引用 `E10-15` 的梯度范数 `0.08571`，而 `E10-15` 实际使用 10-token 轨迹 `e=[0,1,3,6], tail=[0,1,4,8]`（优势 `[+1.0881, +0.7066, ...]`）。 | 初学者照正文手算完去核对章末 `E10-15`（或用 `ddof=1` 样本标准差算得 `0.9423`），发现数字对不上而陷入自我怀疑。 | **根因**：正文教学手算例与代码实验题分别设计了两套合法参数（`RT2-S02` 已验证两套各自算术 100% 精确），但过渡句写成了“即 E10-15 设定”且未声明总体标准差 `ddof=0`。<br>**修复**：先展示公式 `(10-21)` 再代入数值；在 ZH `L818` / EN `L786` 注明“正文采用 12-token 纸笔示范参数，`E10-15` 采用另一组 10-token 独立测试参数（仅共享事件掩码 `(1,0,1)`），组内标准差均取总体标准差 `ddof=0`”。 | **工作量**：`S`<br>**依赖**：`ISS-P0-04`<br>**验收**：中英双语说明清晰，读者手算与 `E10-15` 零混淆。 |
| **`ISS-P1-07`** | D / G | 术语表双源维护（违反 SSOT）且英文部分为空壳：① `chapters/20_appendix-symbols-math.md:378`（EN `L382`）术语表对文本回放比 $\rho_{\mathrm{txt}}$ 仅写 `"15%～30%"`，遗漏了同章 `L145`（EN `L147`）及 `Ch09` 强调的 `"持续预训练/重音频 LoRA 约 50%"` 双档区分；② `docs/glossary.md:312-318` 的 `## English` 小节仅 **7 行导言跳链**，无任何英文术语词条，且与 `Ch20 §20.3` 重复手工维护 151 个中文词条。 | 英文读者打开 `docs/glossary.md` 找不到英文术语解释；读 `Ch20` 前后两张表的读者发现 `15%–30%` 与 `~50%` 口径不一。 | **根因**：`docs/glossary.md` 与 `Ch20 §20.3` 未建立单一数据源生成机制。<br>**修复**：① 在 `Ch20:378`（EN `L382`）补齐“均衡 SFT 15%～30%，持续预训练/重音频 LoRA 约 50%”；② 以结构化 YAML/JSON 或 `Ch20`/`Ch20_en §20.3` 为唯一真源，由脚本自动同步生成含完整中英双语词条的 `docs/glossary.md`。 | **工作量**：`S–M`<br>**依赖**：无<br>**验收**：中英术语表 151+ 词条 100% 完整且单点修改自动同步。 |
| **`ISS-P1-08`** | D | `chapters/04_multistream-omni-architectures.md:539`（及 `chapters_en/04_multistream-omni-architectures.md:520`）`§4.4.3` 线性注意力矩阵结合律核心过渡公式 `$$\mathbf{o}_t = \sum_{\tau \le t} \mathbf{v}_\tau (\mathbf{k}_\tau^\top \mathbf{q}_t) = \left(\sum_{\tau \le t} \mathbf{v}_\tau \mathbf{k}_\tau^\top\right)\mathbf{q}_t = \mathbf{S}_t \mathbf{q}_t$$` 是全章 34 个 `$$` 块中**唯一漏标 `\tag` 的公式**，且 `§4.4.3 L531-555` 从 MoE 直接跳入秩-1 擦除矩阵 $(\mathbf{I}-\beta_t\mathbf{k}_t\mathbf{k}_t^\top)$ 缺乏 2 维向量擦除直觉铺垫。 | 该式正是理解为何 $O(T)$ KV Cache 能压成固定大小状态矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_v\times d_k}$ 的第一关键步，无编号导致后文与习题难以精准锚定引用，且零线性注意力背景读者在此卡壳。 | **根因**：后期增补 Gated DeltaNet 结合律引子时为避免重排 `(4-28)/(4-29)` 漏加了子编号（如 `\tag{4-27a}`），且压缩了几何解释。<br>**修复**：补齐 `\tag{4-27a}`（同步更新 `DISPLAY_COUNTS` 中 `ch04` 元组 `(33,1) -> (34,0)`），并在公式前用 6 行“黑板擦先擦旧值再写新值”的 2 维单位向量数值例讲清秩-1 擦除算子。 | **工作量**：`S`<br>**依赖**：`ISS-P0-04`<br>**验收**：`Ch04` 34/34 公式全编号，中英同步通过 `test_edition_contracts.py`。 |
| **`ISS-P1-09`** | E | **定量图前半部（`make_quant_part1.py`）中文版 4 幅配图存在肉眼确认的标签粘连/重叠**：<br>① `figures/fig07_ch01_context_token_explosion.png` `(b)`（`L784-860`）：横轴 `Whisper` 与 `EnCodec 展平` 粘连为 `WhisperEnCodec 展平`；<br>② `figures/fig25_ch05_ctc_vs_aed_wer.png` `(a)`（`L2343-2436`）：横轴 4 个模型名全面无间距粘连为 `Paraformer-LSenseVoice-LFireRed-AEDFireRed-LLM`；<br>③ `figures/fig33_ch06_seed_tts_frontier.png` `(b)`（`L3056-3153`）：散点 `CosyVoice 3 (1.5B, base)` 与 `MiniMax` 直接重叠；<br>④ `figures/fig34_ch06_capt_gop_scoring.png` `(b)`（`L3156-3219`）：近零柱顶标签 `−0.01029` 与 `0.00000` 撞连成一串 `−0.010290.00000`。 | 读者阅读核心对比图时无法看清模型名称边界与近零负数的真实位数，严重损害出版级质感。 | **根因**：中文版单行标签未像英文版那样拆分为双行（英文版 `fig07_en`、`fig25_en`、`fig33_en` 反而因双行折行未撞车！），且 `audit_figure_layout.py` 对 xtick 紧贴容差漏检。<br>**修复**：在 `scripts/make_quant_part1.py` 对应 4 个函数中采用双行 xtick 标签、近零柱上下错位标注（或保留 3 位小数）与散点 `xytext` 左移微调。 | **工作量**：`S`<br>**依赖**：无<br>**验收**：重绘后 `view_file` 目检 + 收紧后的 `audit_figure_layout.py` 零碰撞。 |
| **`ISS-P1-10`** | E | **定量图后半部（`make_quant_part2.py`）中英文 5 幅配图存在严重文字粘连或出界**：<br>① `figures/fig48_ch09_duplex_turn_latency.png` `(b)`（`L679`）：横轴粘连为 `Freeze-OmGemini Live`；<br>② `figures/fig49_ch09_bargein_fcdr_radar.png` `(b)`（`L760`）：横轴长标签碰撞；<br>③ `figures/fig61_ch12_kv_quant_wer_degrade.png` `(c)`（`L2251`）：横轴标签挤压粘连；<br>④ `figures/fig75_ch16_jailbreak_asr_rates.png` `(a)`（`L3593`）：横轴标签碰撞；<br>⑤ `figures_en/fig45_ch09_emilia_filter_funnel.png` `(b)`（`L286-423`）条内英文 `Shared Latent Rollout` / `Dual Sync` 溢出色块，及 **`figures_en/fig77_ch16_watermark_codec_survival.png` `(a)`**（`figure_en_translations.json:2788-2789`）横轴粘连为 `Neural Codec RecodeNeural Codec Recode`。 | 中英文读者在多张关键评测对比图上遭遇横轴文字叠压成乱码状，无法辨认被对比系统。 | **根因**：多子图并排时单个子图水平像素宽度不足，长模型名未折行或旋转，翻译后英文字符串变长未二次调优。<br>**修复**：统一在 `make_quant_part2.py` 与 `figure_en_translations.json` 中缩写/双行折行（如 `"Codec Recode\n(EnCodec/Mimi)"`、`"Freeze-Omni"` 换行），对 `fig45_en(b)` 窄条改用条外引线标注。 | **工作量**：`S–M`<br>**依赖**：无<br>**验收**：中英双版全部 55×2 张 `part2` 定量图 0 粘连、0 条形文字溢出。 |
| **`ISS-P1-11`** | E / G | **概念架构图 3 处中英排版碰撞/符号易混缺陷** + 布局审计脚本盲区：<br>① **`figures_en/fig132_concept_continuous_lm_calm_vibevoice.png` `(a)`**（`scripts/concept_part4.py:598,600` + `figure_en_translations.json:909`）：左下卡片内 `ε ~ N(0, I)` 与 `LSD 1-step direct (N_FE = 1)` 零间距撞成一串；<br>② `figures/fig109`（`concept_part2.py:917-941`）徽章压虚线、`figures/fig101`（`concept_part1.py:2085`）`CB1..4` 贴圆框边；<br>③ `figures/fig93`（`concept_part1.py:997`）集合并集 `S∪M∪E` 无空格形似英文单词 `SUMUE`。 | 英文读者在 `fig132_en` 读出错误拼接公式；中文初学者在 `fig93` 把三个子集并集误看作未知缩写 `SUMUE`。 | **根因**：`scripts/audit_figure_layout.py:82` 设 `BOX_OVERFLOW_PX = 2.0` 过松，且 `L357` 外层仅遍历 `(FancyBboxPatch, Rectangle, Ellipse)` **漏掉了 `Circle`**（导致 `L363` `isinstance(patch, Circle)` 分支永远死代码不生效）！<br>**修复**：修复 `fig132_en`（`x=5.30` 或双行折行）、`fig109/101` 间距、`fig93` 改为 `$S \cup M \cup E$`；同时把 `Circle` 加入 `audit_figure_layout.py:357` 外层元组。 | **工作量**：`S`<br>**依赖**：无<br>**验收**：`audit_figure_layout.py` 真正覆盖 `Circle` 且 169×2 幅中英概念图全绿通过。 |
| **`ISS-P1-12`** | E / D | `figures/fig78_ch17_avatar_lipsync_offset.png`（`make_quant_part2.py:3962-3963`）与 `figures/fig164_ch18_talking_head_pareto.png`（`L6540-6541`）（中英共 4 张图）同图绘制 `Avatar Forcing (~500 ms)` 与 `AvatarForcing (480+34 ms)` **却未在图面标注年份/arXiv 消歧后缀**。 | 任何只看图不翻阅 `Ch18 §18.2.3 L288-302` 的读者（甚至专业审稿人）都会误判为“同一模型手误重复画了两次”。 | **根因**：2026 年 1 月 KAIST (`arXiv:2601.00664`) 与 2026 年 3 月浙大/快手 (`arXiv:2603.14331`) 发布了仅差一个空格的同名工作，正文虽有专节消歧，但图面标签省略了消歧号。<br>**修复**：**保留双点**，将图面标签改为 `Avatar Forcing (KAIST 2601, ~500 ms)` 与 `AvatarForcing (ZJU/Kling 2603, 514 ms)`，同步更新英文翻译字典。 | **工作量**：`S`<br>**依赖**：无<br>**验收**：读者仅凭图面即可一眼区分两篇独立论文，与 `Ch18 §18.2.3` 100% 呼应。 |
| **`ISS-P1-13`** | E / B | **全书共 `24` 幅由合成机理/随机种子生成的定量图在图面（PNG 标题/角标）缺失“机理仿真 / 教学示意”认识论标识**（经 `RT-S06` 与 `RT-S07` 剔除确定性数学公式图和已标图后精确核定：`make_quant_part1.py` **8 幅** `fig00, fig14, fig15, fig18(b), fig19(b), fig28, fig31, fig34`；`make_quant_part2.py` **16 幅** `fig162, fig45, fig47, fig50, fig72, fig73, fig74, fig76, fig77, fig80, fig84, fig85, fig87, fig160, fig161, fig163`）。 | 初学者极易把 `fig15`（`VQ 62.5% / FSQ 100%` 60 步曲线）、`fig28`（`ECE 0.110→0.008`）或 `fig162`（生成式降噪幻觉对比）误认为某篇真实大模型论文的基准实测跑分并对外误引。 | **根因**：后期新增的 `fig37–43, fig58, fig79` 养成了在图题写 `（机理仿真）/(Simulated)` 的好习惯，但早期绘制的 24 幅合成仿真图仅在代码或正文提及，未打上图面水印徽章。<br>**修复**：向标杆图 `fig38/fig58` 看齐，在这 24 幅图的副标题或右上角统一添加醒目徽章 `［机理仿真 / Mechanistic Sim.］` 或 `［教学示意 / Illustrative］`。 | **工作量**：`M`<br>**依赖**：无<br>**验收**：全书 99 幅定量图 100% 实现“实测标 arXiv、解析标公式、仿真标机理仿真”三分类透明化。 |
| **`ISS-P1-14`** | F / B | **全仓 `20` 个章节练习/实验脚本（覆盖 `338+4` 题）`0` 个学生填空骨架（TODO Stub），且 `16/20` 不支持 CLI 自定义实验参数**：初学者运行 `chapterXX_experiments.py` 只能直接打印写好的完整参考答案。 | 剥夺了初学者“亲手写 3～5 行核心算法（如 RVQ 残差更新、CTC 前缀折叠、Delay Pattern 索引错位、GRPO 组内优势归一化）→ 改超参看崩溃临界点”的主动编程训练。 | **根因**：脚本最初作为教材数值正确性的 CI 回归验算器编写，未区分“教师参考解（Reference Oracle）”与“学生练习台（Student Workbench）”。<br>**修复**：实施 `RT-S09` 设计的**零破坏双模脚手架**——保持 `core/*.py` 零改动确保现有 `64` 个 `test_*.py` 测试模块（`tests/` 共 `65` 个文件）全绿；新增 `codes/chapters/chXX/student/`（每章精选 2–3 道核心必做填空题）并在 `cli_runner.py` 增加 `--mode {ref,student}` 与 `--check-student` 友好诊断，同时为高频实验开放 `--param key=val` 覆盖。 | **工作量**：`L`<br>**依赖**：无<br>**验收**：默认 `unittest` 100% 全绿；`--mode student` 提供清晰公式提示与形状/数值对比反馈，新增 `test_student_stubs.py` 通过。 |
| **`ISS-P1-15`** | F | **新手第一公里 CLI 健壮性缺陷**：① `codes/chapters/ch00/quickstart_demo.py` **完全忽略 `--help` / `-h`**，直接耗时 `1.52s` 跑完全程输出；② `codes/chapters/ch00/first_omni_lab.py`（`README.md:57` 给新人的**第一条命令**！）传入边界值 `--pool 0` 直接崩溃抛出裸 `ZeroDivisionError: float division by zero`，传入 `--pool -2` 抛出裸 `ValueError: can only specify one unknown dimension`。 | 初学者习惯性敲 `--help` 却看到满屏实验输出而困惑；试探性改参 `--pool 0` 立刻遭遇未捕获 Python 堆栈报错。 | **根因**：`quickstart_demo.py` 未接入 `argparse`；`first_omni_lab.py` 未对 `--pool >= 1`、`--q-max >= 1`、`--bits >= 1` 做入口参数合法性校验。<br>**修复**：为 `quickstart_demo.py` 补齐 `argparse`（`<0.2s` 秒回帮助并支持 `--lang {zh,en}`）；在 `first_omni_lab.py` 入口用正整数校验器拦截非法参数并打印教学提示（例如“池化步长 `--pool` 必须为 >=1 的整数，试着对比 `--pool 1` 与 `--pool 4`”）。 | **工作量**：`S`<br>**依赖**：无<br>**验收**：`--help` 均在 `<0.2s` 正常返回；非法参数退出码 `2` 且零裸 Python Traceback。 |
| **`ISS-P1-16`** | F / E | `assets/readme/lab/lab03_flow_matching_ode.html:98-99` 主标题直称 **`"把纯噪声雕琢成人声"`**，顶部却**漏掉了**像 `lab01:91`（`"实现说明：本页的残差衰减是解析谐波近似……"`）、`lab05:224`、`lab06:255` 那样醒目的 `实现说明（implnote）` 合成代理免责框。 | 初学者点击播放听到机械共振峰合成音时，容易误以为“流匹配 TTS 模型的真实人声就是这种电子蜂鸣质感”，产生错误技术认知。 | **根因**：`lab01/05/06` 后期补齐了 `implnote` 认识论声明框，`lab03` 仅在副标题一笔带过 `"元音共振峰音频"` 未单列醒目说明框。<br>**修复**：在 `lab03_flow_matching_ode.html:99` 下方补齐与 `lab01` 同样式的双语 `implnote` 框（明确 2D 向量场与 16 kHz 元音共振峰为浏览器离线教学解析代理，真实神经流匹配声码器试听引导至 `Ch03/Ch06` 真实人声对比组）。 | **工作量**：`S`<br>**依赖**：无<br>**验收**：6/6 个交互实验室顶部认识论声明口径 100% 统一。 |
| **`ISS-P1-17`** | A / G | **三层架构挂接断链与入口首屏过载**：① `README.md:11` 首屏单行堆叠 8 个平级入口链接，缺乏按读者基础的 3 秒分流卡片；② `8+8` 本高质量研究手册 `HB-00..07` 被深藏在代码目录 `codes/chapters/ch00/research{,_en}/`，静态站顶栏无独立一级分区，且主教材有 **7 章未回链对应手册、13 章未内嵌对应浏览器交互实验室（`Lab 1–6`）入口**。 | 初学者在入口迷路，而读到中后期的进阶读者又根本不知道仓库深处还藏着 `473 KB` 的实战手册和 6 个免安装交互实验室。 | **根因**：演进过程中新增资产按历史脚本方便存放（挂在 `ch00/research` 以绕开章节计数门禁），未在站点 IA 与各章章首建立统一导流挂钩。<br>**修复**：① 将 `README` 首屏重构为三张醒目分流卡（🌱 零基础入门线 / 🛠️ 系统工程师线 / 🔬 研究者综述与手册线）；② **不移动 `codes/chapters/ch00/research` 物理目录**（规避 12 文件/21 处硬编码迁移风险），但在 `site/` 顶栏增设“研究手册（HB-00..07）”与“交互实验室（Labs）”一级导航下拉菜单，并在相关章节章首统一补齐 `🧪 配套交互实验室` 与 `📘 配套研究手册` 徽章。 | **工作量**：`M`<br>**依赖**：无<br>**验收**：100% 相关章节均可一键直达配套 Lab 与 HB，静态站顶栏 1 次点击可达全部 8 本手册与 6 个实验室。 |
| **`ISS-P1-18`** | F / G | **`assets/audio/real_voice/` 下的 9 段真实人声对照 WAV 仅在第 3 章（`03_neural-codecs-tokenizers.md`）内嵌使用**，未在同样急需“合成代理音 vs 真实语音”听觉锚点的第 5 章（ASR 抗噪/混响）、第 6 章（TTS 韵律/声码器伪影）、第 11 章（全双工打断）或第 17 章（水印听感无损性）建立对照试听组。 | 读者在第 3 章之外各章听到的百余段 `.wav`（存放于 `codes/chapters/ch*/audio/` 的 112 段合成音频）全是合成谐波/脉冲代理音，容易对语音任务的主观音质（MOS/PESQ）缺乏真实人声感知参照。 | **根因**：`real_voice` 语料引入较晚，仅完成了第 3 章神经编解码器的挂接。<br>**修复**：复用已获合规授权的 `real_voice` 短句（零新增版权风险），为 `Ch06`（声码器相位/过平滑对比）、`Ch11`（打断截断尾音）和 `Ch17`（潜空间水印前后盲听）各增补 1 组（2–3 段）真实人声内嵌播放器，并在其余合成音频播放器旁统一标注 `[合成机理听觉示意]`。 | **工作量**：`M`<br>**依赖**：无<br>**验收**：核心生成/安全章节均具备真实人声试听锚点，所有音频校验哈希与组内响度对齐门禁全绿。 |
| **`ISS-P1-19`** | E / G | `assets/readme/course-cover.svg` 与 `course-cover-en.svg` 首页信息图中，**`115` 个 `<text>` 节点里有 `81` 个（`70.4%`）字号小于 `9px`（最小仅 `7.0px`）**。 | 在普通笔记本屏幕或手机端浏览 `README` 首页时，封面架构图内 70% 的小字模糊难辨，反而给初学者造成“密密麻麻看不清”的第一印象压迫感。 | **根因**：试图在一张静态封面 SVG 内塞入全书 25 章微观模块细节。<br>**修复**：封面 SVG 做“减字提号”重构——只保留五部曲宏观数据流与 6 大核心模块（最小字号硬控 `>= 10.5px`），微观章节映射交由下方可缩放 HTML 导航表或 `fig88` 承担。 | **工作量**：`S–M`<br>**依赖**：无<br>**验收**：`course-cover{,-en}.svg` 内全部 `<text>` 节点 `font-size >= 10px`，移动端清晰可读。 |
| **`ISS-P1-20`** | G | 两卷出版级 PDF（`dist/omni-lm-tutorial.pdf` 1,244 页 & `dist/omni-lm-tutorial-en.pdf` 1,295 页）存在两处排版可用性短板：① **第 2 页总目录（TOC）仅有章节标题链接，缺失右侧对应页码**；② 中文 PDF 窄列比较表（如 **p.33** 等多列对照表）出现 **`"第 13\n章"`、`"第 14\n章"` 孤字断行折行**。 | 打印阅读或平板分屏查阅 PDF 的读者无法从目录看出每章起始页与篇幅厚度；窄表孤字断行影响出版美观。 | **根因**：`scripts/build_pdf.py` 的 CSS `@page` / WeasyPrint 目录模板未启用 `target-counter(attr(href), page)` 页码生成，且表格短引用未加 `white-space: nowrap` 或不换行空格 `第&nbsp;13&nbsp;章`。<br>**修复**：在 `build_pdf.py` 目录样式表加入 `content: leader('.') target-counter(attr(href), page)` 自动渲染页码；对表格内 `第 XX 章` / `Ch. XX` / `式 (X-Y)` 注入不换行保护或设定最小列宽。 | **工作量**：`S`<br>**依赖**：无<br>**验收**：中英 PDF 目录 100% 显示精确页码，p.33 等多列表格零 `"第 XX\n章"` 孤字折行，630 条 PDF 书签保持全绿。 |

### 2.3 P2 级打磨与工程卫生问题（14 项）

1. **`ISS-P2-01`｜[视角 H] 工作区存在未提交变更与 `1.50 GiB` 本地临时文件堆积**：宿主仓库 `git status` 预存未提交的 `M .gitignore`，且 `tmp/` 下堆积 **`5,846` 个历史草稿/渲染中间文件（`1,610,021,425 B ≈ 1.50 GiB`）** 及 `.dsh-meow/`、`dist/.publication.lock`、多处 `.DS_Store` 与 `__pycache__/`。*修复*：核对提交 `.gitignore` 规则，清理本地 `tmp/` 历史垃圾（工作量 `S`）。
2. **`ISS-P2-02`｜[视角 E] 约 `40/99` 幅定量图及其 `figure*.json` 文件名残留历史旧章号 `_chXX_` 前缀**：如第 3 章引用的 `fig80_ch18_tonal_f0_collapse.png`、第 10 章引用的 `fig56/57/58_ch11_*`、第 14 章引用的 `fig65/66/68_ch13_*`、第 17 章引用的 `fig76/77_ch16_*`。链接虽 100% 有效，但初学者对照源码与目录时易困惑。*修复*：保持短期不动防断链，或在文档/代码注释中注明“`figNN` 全局唯一图号为主键，`_chXX_` 为历史创建槽位号”（工作量 `S`）。
3. **`ISS-P2-03`｜[视角 F] 7 个音频/验证脚本内部保留了重编号前的旧章号函数名**：`RT2-S07` 检出 `codes/chapters/ch11/examples/generate_ch11_audio.py:143`（`synthesize_all_ch09_assets`）、`ch13/...:205`（`ch12`）、`ch15/...:205`（`ch14`）、`ch16/...:206`（`ch15`）、`ch17/...:144`（`ch16`）、`ch19/...:342`（`ch18`）及 `appendix_c/verify_gate3.py:65`（`verify_sec_21_1_...`）。*修复*：统一重命名为当前章号并保留别名兼容单测（工作量 `S`）。
4. **`ISS-P2-04`｜[视角 F / G] `16/18` 个 `generate_ch*_audio.py` 音频脚本不支持 `--lang {zh,en}` 且缺命令行改参试听开关**：仅 `ch05`、`ch06` 支持 `--lang`；`generate_ch03_audio.py --help` 仅支持 `--check/--guide/--output-dir`。*修复*：统一补齐 `--lang` 并为 `ch00/ch03` 代表脚本开放 `--custom-q` / `--custom-sr` 输出至 `/tmp` 供读者实验（工作量 `M`）。
5. **`ISS-P2-05`｜[视角 F] `ch09` 练习脚本命名风格不一致且 2 个运行器略超 `0.6s` 软目标**：`codes/chapters/ch09/chapter09_experiments.py` 仅定义私有 `_run_e09_01..12`（无公开 `solve_e09_*`），且 `E09-09/10/12` 未归口 `core/data_pretraining.py`；`ch02`（~0.95s）与 `ch07`（~0.69s）单章运行略超 `0.6s` 软建议。*修复*：为 `ch09` 导出公共包装函数，微调 `ch02/07` 默认采样网格点数（工作量 `S`）。
6. **`ISS-P2-06`｜[视角 F / D] `HB-07`（`07_capstone_voice_agent_and_omni_sft.md:44,95,326`）未显式提示需先将 §2.3 代码块另存为 `phantom_rollback.py`**：全仓无独立 `phantom_rollback.py` 文件（复用实现在 `codes/chapters/appendix_b/core/cascade_triage.py:534`），初学者直接执行 `L95` `from phantom_rollback import ...` 会报 `ModuleNotFoundError`。*修复*：在 `HB-07:44,325` 明确注明先另存 §2.3 代码块或改为 `from codes.chapters.appendix_b.core import PhantomRollbackController`（工作量 `S`）。
7. **`ISS-P2-07`｜[视角 G] `Ch20` 与 `Ch22` 顶部导览表共 `16` 处 `#sec-20-*` / `#sec-22-*` 锚点在 GitHub 原生 Markdown 视图下无法点击跳转**：构建后的 `site/20_*.html` 与 `site/22_*.html` 已由 `build_site.py` 自动注入 `id="sec-20-1"` 故网页与 PDF 100% 正常，但 `chapters{,_en}/20_*.md`（`L15-18`）与 `22_*.md`（`L17-20`）未像其他章那样在 `## 20.x` 前写显式 `<a name="sec-20-1"></a>`。*修复*：在 4 个附录文件的二级标题前补齐显式 `<a name="sec-20-x"></a>`（工作量 `S`）。
8. **`ISS-P2-08`｜[视角 E] 定量图 6 处次要曲线穿字/贴边微瑕（100% 可读但可打磨至出版完美）**：`fig17` ZH（`make_quant_part1.py:1653` 绿虚线穿 `BigCodec` 的 `1-cb`）、`fig41(b)` ZH & EN（`L3725` 橙虚线轻穿 `目标 / Target`）、`fig18_en(b)`（`L1792` 绿注释框盖蓝虚线）、`fig19_en(a)`（`L1846` 竖点线穿 `97 ms (80 + 17)`）、`fig81_en(a)`（`make_quant_part2.py:4464` 绿框右缘微越右轴线）、`fig50_en(b)/65_en(b)/66_en(a)/69_en(b)` 轻微贴边。*修复*：统一加半透明白底 `bbox` 或微调 `xytext` 偏移（工作量 `S`）。
9. **`ISS-P2-09`｜[视角 E] 概念图 5 处轻微视觉/文案可打磨项**：`fig131(a)` ZH/EN（`concept_part4.py:372` `+X` 轴箭头轻擦标签）、`fig138_en`（`figure_en_translations.json:2336` 标题 `Tokenizers' bias` 宜改为 `clean-speech tokenizer bias`）、`fig144_en(a)`（红色虚线箭头终点落向 `t=5, _` 行而非 `k`）、`fig150_en(b)`（VAP 四窗宽 `0.2s/0.4s/0.6s/0.8s` 宜标为累计区间 `0–0.2s / 0.2–0.6s / 0.6–1.2s / 1.2–2.0s` 防误读）、`fig154(b)`（`concept_part5.py:1761` `EER Thr.` 与左上图例间距偏紧）。*修复*：微调坐标与翻译词条（工作量 `S`）。
10. **`ISS-P2-10`｜[视角 D] 全书 `154` 处（ZH 154 == EN 154）无 `\tag` 的独立 `$$...$$` 公式块边界约定未明文化**：其中绝大多数位于 `<details>` 习题解答中间演算步骤（如 `Ch18` 24 处、`Ch20` 27 处、`Ch10` 13 处、`Ch22` 11 处），属合理免编号；但正文区有少数关键过渡式（如 `Ch04:539`、`Ch05:228,554,616`、`Ch06:314`）未编号。*修复*：在写作宪章中明文规定“正文核心定义/定理块级公式一律带 `\tag`，习题折叠块内中间代数展开式免 `\tag`”，并为 `Ch05/Ch06` 4 处正文关键式按需补编号（工作量 `S`）。
11. **`ISS-P2-11`｜[视角 D / G] 双语习题最终答案区 `14` 处轻微中间算式详略不对称（零算术冲突）**：如 `Ch08 E08-02`（ZH `L762` 仅写 `少算一半（-11.04 dB）`，未像 EN `L743` 那样对照写出 `instead of -22.08 dB`）、`Ch21 E21-07`（ZH `L605` / EN `L595` 最终答案未复述 `🔑 关键一步` 已算出的 `0.78%` 与 `66.34%`）、以及 `E04-03/17`、`E06-04/15/18`、`E10-06/09`、`E18-06` 中一侧多写了 1 步中间加减乘除。*修复*：补齐 `E08-02` ZH 的 `-22.08 dB` 与 `E21-07` 的第一问数值重申（工作量 `S`）。
12. **`ISS-P2-12`｜[视角 F] `lab02_delay_pattern_tmrope.html:94` 与 `duplex-compare{,-en}.svg` 轻微优化项**：`lab02` 顶部可补一行“延迟数值为按帧步长计算的理论调度下界”；`duplex-compare*.svg` 最小字号 `8.1px` 建议上调至 `>=9.5px`（工作量 `S`）。
13. **`ISS-P2-13`｜[视角 F] `codes/` 内 4 处良性 `except ...: pass` 与 25 个超 `120` 行长函数可读性打磨**：`cli_runner.py:280,287` 可将宽泛 `Exception` 收窄为 `(TypeError, ValueError)`；`core/*.py` 剩余 `18.5%`（`144/780`）辅助函数可补齐 1 行 docstring 及对应教材公式号（工作量 `M`）。
14. **`ISS-P2-14`｜[视角 H] `reports/quant_part1_data.json` 与 `quant_part2_data.json` 汇总结构键集合不完全对称**：99 个单图 `codes/chapters/*/reports/figure*.json` 的顶层 8 键 Schema 100% 统一（`chapter, figure, generator_inputs, metrics, schema_version, seed, source_script, source_script_sha256`），但两份顶层聚合快照内部条目粒度略有历史差异。*修复*：统一聚合导出器字段规范（工作量 `S`）。

### 2.4 红队对抗证伪存档：本轮被果断排除/降级的 5 项假阳性指控（防过度维修）

为保证本报告每一处施工建议均经得起源码对质，以下记录第 2～4 波初步怀疑、但在第 5～6 波独立红队交叉复核中**被证伪撤回或精确纠偏**的 5 个事项：

1. **【已证伪撤回】“`fig78 / fig164` 把同一个 `Avatar Forcing` 模型手误画了两次”**：`RT-S07` 核查 `reports/paper_readings.tsv:699,744` 与 `Ch18 §18.2.3 L288-302` 证实，`Avatar Forcing`（`arXiv:2601.00664`）与 `AvatarForcing`（`arXiv:2603.14331`）是两篇完全独立的 2026 论文，绝不可删点（已转为 `ISS-P1-12` 图面加注 arXiv 短号消歧）。
2. **【已证伪纠偏】“`make_quant_part1.py` 有 28/34 幅仿真图漏标仿真标签”**：`RT-S06` 逐函数审计证实，其中 12 幅是精确数学定理/解析公式曲线（本非合成假数据），另有 12 幅/子图已在标题或轴标签明确写明 `（机理仿真）/（解析模型）/（示意）`，真正漏标的精确数量为 **8 幅**（连同 `part2` 16 幅归入 `ISS-P1-13`）。
3. **【已证伪撤回】“`Ch09` 的 `E09-01..08` 用了 `###` 导致目录层级错位”**：`RT-S05` 核查 `09_data-engineering-and-multimodal-pretraining.md:753-1030` 与 `site/09_*.html:462,1850` 证实，全部 8 题均规范使用 `####`（H4），与 `Ch10` 完全一致，HTML TOC 零错位。
4. **【已证伪撤回】“`figures_en/fig44_ch08_sam_audio_stem_snr.png` 存在 P1 图例碰撞”**：`RT2-S04` 独立 `view_file` 像素级复核确认图例与右上角徽章分离清晰、零碰撞，予以撤回；同时将 `fig41_en(b)` 与 `fig81_en(a)` 从 P1 校准降级为 P2 微瑕。
5. **【已证伪纠偏】“`Ch23` 参考文献独立章节缺失”与“`Ch18` 习题占比 55.9% 属缺陷”**：全书 `25` 章精确由 `00_overview` + `00a_quickstart` + `00_math`（3 章）+ `01..19`（19 章）+ `20..22`（3 个附录）= **25 章**组成（`book_manifest.json` 原生设计无 `Ch23`）；而 `Ch18` 的 12 道习题均收在 `<details>` 折叠块内，不占首屏正文，属高价值零 GPU 具身音频算例反例。

## 3. 全资产与逐章记分卡（Full Asset & Chapter Scorecard）

> **度量真源声明**：下表全部字节数、KB（`bytes / 1024`）、`235 KB` 软上限余量、总行数/正文行/习题行占比、习题数、`\tag` 公式数、无 `\tag` 块级 `$$` 数、表格/插图/`.wav` 引用数、去重 arXiv 数、证据锁条数（`paper_readings` + `catalog_readings` + `claim_readings`）及渲染后 HTML `<ol start="2">` 断裂数，均由终轮红队 `RT2-S08` 与静态站扫描器对真源快照确定性计算得出，**零估算、零手抄误差**。五项教学评分（10 分制）含义：`新`=零基础友好度，`结`=结构清晰度，`洽`=概念自洽度（无未定义先用/倒置），`厚`=解释厚度（直觉散文相对于文献密度的充裕度），`协`=代码/配图/音频协同度。

### 3.1 全部 25+25 章硬指标与教学五维记分卡总表

| ID | 精确文件名（`chapters/` & `chapters_en/`） | ZH KB (余235) / EN KB | ZH 总/正文/习题行 (习题%) | 题数 ZH/EN | `\tag` / 无`\tag` | 表/图/WAV | 去重 arXiv (每百正文行) | 证据锁 | HTML `<ol=2>` ZH/EN | 五维评分 `新/结/洽/厚/协` | 核心诊断与首要手术方向 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `overview` | `00_overview.md` | 49.7 (+185.3) / 46.7 | 406 / 406 / 0 (0.0%) | 0/0 | 0 / 0 | 19/2/0 | 0 (0.00) | 0 | 0/0 | `7.5/7.8/7.0/8.0/8.5` | 全景路线图扎实，但 `L374`（EN `L378`）残留回第0章读关卡2a过时指引，推荐顺序需支持 `Ch11->Ch10`。 |
| `quickstart` | `00a_quickstart.md` | 29.0 (+206.0) / 28.3 | 368 / 368 / 0 (0.0%) | 0/0 | 0 / 2 | 5/1/0 | 0 (0.00) | 0 | 0/0 | `8.8/9.0/9.0/8.5/9.0` | **零基础友好标杆**：10 分钟纯 NumPy 跑通全链路；仅需修复配套 `quickstart_demo.py --help` 与 `first_omni_lab --pool 0`。 |
| `ch00` | `00_math-foundations.md` | **51.4 (+183.6)** / 51.6 | 573 / 314 / 259 (45.2%) | 8/8 | 12 / 1 | 7/8/4 | 0 (0.00) | **0** | 0/0 | **`3.8/6.5/6.0/3.2/8.2`** | **P0 底座截肢重灾区**：纯独立散文仅 44 行（1,891 字），`§0.2.4` 15 行塞完注意力/KV/GQA 却考 `E00-08`；须利用 183 KB 余量原地扩写至 ~145 KB。 |
| `ch01` | `01_problem-definition.md` | 89.1 (+145.9) / 90.0 | 894 / 466 / 428 (47.9%) | 12/12 | 14 / 0 | 10/5/0 | 29 (6.22) | 22 | 0/0 | `7.6/8.5/7.2/8.0/8.5` | 速率失配与上下文爆炸抓得极准；需修 `L196` `625×` 漏主语、`fig07(b)` 粘连，并植入《11项度量衡与4类许可速查卡》。 |
| `ch02` | `02_acoustic-frontends-ssl.md` | 121.7 (+113.3) / 125.3 | 1285 / 763 / 522 (40.6%) | 16/16 | 34 / 0 | 9/8/6 | 59 (7.73) | 39 | 0/0 | `7.8/8.6/8.4/8.2/9.0` | **优质基石章**：10 秒音频帧率追踪与 CIF 手算极佳，配图 `fig09-13` 零碰撞；仅运行器 ~0.95s 可微优化。 |
| `ch03` | `03_neural-codecs-tokenizers.md` | 128.6 (+106.4) / 130.9 | 1375 / 741 / 634 (46.1%) | 20/20 | 33 / 0 | 9/11/10 | 74 (9.99) | 67 | 0/0 | `6.5/7.8/8.0/6.4/9.5` | STE/FSQ/声调坍塌与真实人声试听极出色；但 `§3.1 L180` 双 Householder 缺几何图解，`§3.3.2` 6 行堆砌 16 个分词器需下沉折叠。 |
| `ch04` | `04_multistream-omni-architectures.md` | 124.5 (+110.5) / 118.8 | 1402 / 720 / 682 (48.6%) | 18/18 | 33 / **1** | 14/10/2 | 45 (6.25) | 33 | 0/0 | `7.2/8.4/8.2/7.4/9.2` | Delay Pattern 与 Qwen2.5 40ms TMRoPE（`fig21`）讲解透彻；最大断崖在 `§4.4.3 L539` Gated DeltaNet 漏 `\tag` 且秩-1 擦除缺 2D 直觉例。 |
| `ch05` | `05_asr-translation-speaker.md` | **158.7 (+76.3)** / 162.4 | 1454 / 731 / 723 (49.7%) | 20/20 | 25 / 3 | 13/10/6 | **105 (14.36)** | **90** | 2/2 | **`4.8/5.8/7.2/4.6/8.4`** | **P0 综述过载冠军**：731 行正文塞 105 篇 arXiv，`§5.2.5` 并入语码转换、`§5.4.2` 14 行扫过 4 代说话人日志，`fig25(a)` 严重粘连；须设双轨地图并将长尾文献折叠下沉。 |
| `ch06` | `06_tts-speech-generation.md` | 148.7 (+86.3) / 148.3 | 1466 / 764 / 702 (47.9%) | 18/18 | 23 / 3 | 11/10/6 | 72 (9.42) | 58 | 0/0 | `6.8/8.0/7.5/7.0/8.6` | `L37-39` 30 秒直线流热身与 `L240` 微引桥设计好；需修 `fig33(b)/34(b)` 标签碰撞、`L314` 协方差恒等式铺垫、15 处未定义 `Lxx` 许可代号及 `Lab 3` 免责声明。 |
| `ch07` | `07_audio-understanding-reasoning.md` | 148.0 (+87.0) / 146.1 | 1417 / 744 / 673 (47.5%) | 16/16 | 19 / 8 | 19/9/6 | **87 (11.69)** | 65 | 3/3 | `6.4/7.5/7.4/6.2/8.8` | 音频 CoT 反缩放律与 SAE 机理解释新颖，`fig37-39` 仿真标注规范；但文献密度偏高（11.7/百行）、`§7.4` 前置调用 RLVR/GRPO 需挂接第0/10章微桥，修 3 处 `<ol=2>`。 |
| `ch08` | `08_music-sfx-av-generation.md` | 144.7 (+90.3) / 141.4 | 1369 / 688 / 681 (49.7%) | 16/16 | 22 / 5 | 14/8/6 | 71 (10.32) | 67 | 0/0 | `6.8/7.9/7.3/6.8/8.8` | 音画同步 ITU-R BT.1359 符号统一严谨（`fig43`）；存在 **25 处**未定义先用的 `L01–L25` 许可代号与 `E08-02` 中文漏写 `-22.08 dB` 对照值。 |
| `ch09` | `09_data-engineering-and-multimodal-pretraining.md` | 123.0 (+112.0) / 118.6 | 1080 / 725 / 355 (32.9%) | 8/8 | 10 / 2 | 22/6/4 | 54 (7.45) | 27 | 8/8 | `7.9/8.5/8.4/8.2/8.4` | **篇幅配比最健康章节（习题占 32.9%）**：Emilia 过滤漏斗与 MinHash/Packing（`fig148`）极清晰；需修 8 处 `<ol=2>`、`fig45_en(b)` 溢框及 `ch09` 私有 `_run_e09_*` 接口。 |
| `ch10` | `10_sft-preference-and-audio-rl.md` | **170.8 (+64.2)** / 168.0 | 1727 / 1012 / 715 (41.4%) | 18/18 | 24 / 13 | 25/9/4 | 75 (7.41) | 41 | 1/1 | **`4.5/6.8/4.2/5.8/8.5`** | **P0 依赖倒置与 RL 断崖核心**：虽然“一条主方程六枚旋钮”收束极佳，但 0 次解释 MDP、11 次外包附录 C、`§10.5.1` 依赖未学的 Ch11 五态机且混接两套 FCDR 参数。 |
| `ch11` | `11_full-duplex-dialogue.md` | 150.8 (+84.3) / 147.0 | 1425 / 687 / 738 (51.8%) | 18/18 | 25 / 2 | 24/10/10 | 46 (6.70) | 33 | 12/12 | `8.2/8.6/8.8/8.0/9.0` | **初学者直觉开篇典范**：对讲机 vs 电话切入五态机、Schmitt 空可行域与 VAP 热图极清晰，且对 Ch10 近乎零反向依赖；需修 12 处 `<ol=2>` 与 `fig48(b)/49(b)` 粘连。 |
| `ch12` | `12_voice-agent-engineering.md` | 160.4 (+74.6) / 162.4 | 1501 / 833 / 668 (44.5%) | 18/18 | 21 / 1 | 23/8/6 | **24 (2.88)** | 18 | 15/15 | `8.4/8.8/8.8/8.8/8.8` | **系统工程教学标杆**：文献密度仅 2.88/百行，把空间留给 5 秒订票通话追踪、WebRTC vs TCP HoL（`fig149`）与幻影上下文回滚；仅需修 15 处 `<ol=2>`。 |
| `ch13` | `13_streaming-serving-edge.md` | 158.9 (+76.1) / 160.8 | 1412 / 701 / 711 (50.4%) | 18/18 | 23 / 4 | 20/9/16 | 44 (6.28) | 34 | 1/1 | `7.8/8.5/7.8/8.0/9.2` | 厨房备菜类比 Roofline、三池解耦（`fig125`）与 16 段试听音频结合极好；需修 `L9` 误引第0章 OT-CFM、11 处未定义 `Lxx` 代号及 `fig61(c)` 标签挤压。 |
| `ch14` | `14_evaluation-benchmarks-selection.md` | 128.9 (+106.1) / 129.3 | 1345 / 781 / 564 (41.9%) | 16/16 | 17 / 2 | 20/7/4 | 57 (7.30) | 39 | 1/1 | `8.3/8.8/8.6/8.4/8.8` | 30 秒病态榜单找茬、Whisper 归一化五陷阱与商用拒签演练极实用；应维持第14章位置不动，仅抽 1 页基础指标/许可卡前置至 `Ch01`。 |
| `ch15` | `15_spatial-array-enhancement-bridge.md` | 148.7 (+86.3) / 157.0 | 1361 / 762 / 599 (44.0%) | 14/14 | 29 / 7 | 15/7/8 | 57 (7.48) | 53 | **17/17** | `7.6/8.3/8.6/7.8/8.9` | 与姊妹书《麦克风阵列信号处理》边界清晰，`fig153` 双耳圆锥对新手极友好；需修全书最多的 **17 处** `<ol=2>` 及 `fig162` 补标机理仿真。 |
| `ch16` | `16_continuous-and-diffusion-audio-lm.md` | 148.5 (+86.5) / 146.4 | 1377 / 774 / 603 (43.8%) | 14/14 | 27 / 9 | 12/6/12 | 36 (4.65) | 20 | 1/1 | `7.4/8.4/8.2/8.0/8.6` | 文献密度克制（4.65/百行），CALM 连续自回归与离散扩散三阶脉络清楚；需修 `L11` 误引第0章连续流匹配、`fig132_en(a)` 公式碰撞及 `fig72-74` 仿真标签。 |
| `ch17` | `17_safety-watermarking-privacy.md` | 149.7 (+85.3) / 143.8 | 1321 / 717 / 604 (45.7%) | 14/14 | 29 / 10 | 10/7/18 | 66 (9.21) | 64 | 1/1 | `7.7/8.4/8.5/7.8/8.8` | 心理声学掩蔽与 `min-tDCF`（`fig154`）、18 段攻防音频极扎实；需修 `fig75(a)` ZH 与 `fig77(a)` EN 横轴碰撞，并可补 1 组 `real_voice` 水印盲听。 |
| `ch18` | `18_embodied-av-avatars-gui-agents.md` | 135.9 (+99.1) / 134.3 | 1355 / 598 / 757 (55.9%) | 12/12 | 22 / 26 | 21/5/4 | 42 (7.02) | 38 | 0/0 | `7.6/8.2/8.6/7.8/8.8` | 多时钟锁相（`fig136`）、Audio-VLA（`fig137`）与 `§18.2.3` 同名双论文消歧非常严谨；仅需在 `fig78/164` 图面同步加注 `(2601)/(2603)` 消歧标签。 |
| `ch19` | `19_clinical-neuro-and-scientific-acoustics.md` | 102.5 (+132.5) / 102.8 | 937 / 446 / 491 (52.4%) | 11/11 | 15 / 9 | 12/5/8 | 62 (13.90) | 47 | 0/0 | `7.2/7.8/8.5/6.8/8.5` | 已明确标 `[★★ 跨学科科学声学选修]` 且已把保调量化前移至 `Ch03 §3.3.4`，定位合理；建议 4 个学科各标 1 篇必读代表作减轻并列阅读负荷。 |
| `appendix_a` | `20_appendix-symbols-math.md` | 117.6 (+117.4) / 116.4 | 1216 / 537 / 679 (55.8%) | 15/15 | 1 / 27 | 25/2/0 | 0 (0.00) | 0 | 5/5 | `8.5/8.6/8.0/8.5/8.5` | `2×2 swapaxes` 与通俗类比极贴心；需修 `L378` $\rho_{\mathrm{txt}}$ 漏写 `~50%` 档位、5 处 `<ol=2>`、补 `<a name="sec-20-*">` 并与 `docs/glossary.md` 单源合并。 |
| `appendix_b` | `21_appendix-guide.md` | 90.6 (+144.4) / 90.5 | 880 / 341 / 539 (61.3%) | 12/12 | 8 / 8 | 23/2/0 | 37 (10.85) | 0 | 1/1 | `8.4/8.8/8.8/8.2/9.0` | 六级级联排障图（`fig141`）与故障码体系极具实战价值；仅需修 `L192` 1 处 `<ol=2>` 及在 `E21-07` 最终答案复述 `(1)` 的两个百分比。 |
| `appendix_c` | `22_appendix-advanced-math.md` | 111.4 (+123.6) / 110.6 | 1081 / 904 / 177 (16.4%) | 6/6 | 60 / 11 | 7/4/0 | 2 (0.22) | 2 | 0/0 | `7.5/9.0/9.2/8.8/9.0` | 关卡 3 高等数学统一推导严密，`fig142` 依赖总图堪称全书最佳概念图；仅需在二级标题前补显式 `<a name="sec-22-*">` 兼容 GitHub 原生跳转。 |
| **合计 / 均值** | **25+25 份中英章节** | **3,091.8 KB / 3,077.3 KB** | **30,027 / 16,523 / 13,504 (45.0%)** | **338/338** | **526 / 154** | **389/169/140** | **唯一 823 / 累计 1,144** | **857** | **68/68** | **`7.1 / 8.1 / 7.9 / 7.3 / 8.8`** | **底层算术、双语对齐与工程协同接近满分；短板高度集中于 `Ch00` 过薄、`Ch05/03/07` 综述过载与 `Ch10` 依赖倒置。** |

### 3.2 全部 8+8 本高级研究手册（`codes/chapters/ch00/research{,_en}/`）记分卡

| 手册 ID | 精确文件名 | ZH / EN KB | ZH / EN 行数 | 去重 arXiv | 证据锁 (`P+C+Cl`) | 主教材入链次数 (ZH/EN) | 质量评分 (10分) | 审计诊断与信息架构升级动作 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `HB-00` | `README.md` | 10.66 / 11.15 | 87 / 87 | 0 | `0` | 6 / 6 | `8.5` | Layer-3 研究层总入口，双语对齐完整，但在静态站顶栏缺少一级直接入口。 |
| `HB-01` | `01_codecs_and_tokenizers.md` | 52.99 / 53.63 | 661 / 662 | 42 | `8 (5+0+3)` | **仅 2 / 2** | `8.8` | 深度极佳，恰好可承接 `Ch03 §3.3.2` 下沉的长尾分词器综述；需增加从 `Ch02/03/04` 的醒目导流链接。 |
| `HB-02` | `02_asr_tts_and_omni_models.md` | 48.40 / 48.73 | 559 / 559 | 52 | `2 (2+0+0)` | 9 / 9 | `8.8` | 非常适合作为 `Ch05` 与 `Ch06` 瘦身后的“2025–2026 模型全景档案库”。 |
| `HB-03` | `03_training_sft_and_rl_recipes.md` | 58.65 / 57.57 | 628 / 626 | 26 | `0` | 10 / 10 | `9.0` | 训练配方详实且 0 行号锁，可自由补充实验超参排障卡。 |
| `HB-04` | `04_serving_edge_and_voice_agents.md` | 62.19 / 61.29 | 780 / 784 | 26 | `2 (0+0+2)` | 14 / 14 | `9.1` | 与 `Ch12/Ch13` 工程部署衔接紧密，实用价值极高。 |
| `HB-05` | `05_exercises_audio_and_labs.md` | 38.51 / 38.47 | 280 / 279 | 1 | `0` | **仅 3 / 3** | `8.6` | 汇总实验与试听方法，应在 `00a_quickstart` 与全部章节实验区顶栏挂接。 |
| `HB-06` | `06_benchmarks_errata_and_licenses.md` | 123.76 / 125.95 | 641 / 647 | **274** | **`262 (77+176+9)`** | 48 / 46 | `9.4` | 全仓最权威的基准勘误与许可总表；被 262 条证据锁严格保护，需修 `Ch05/Ch08` 英文少 2 处入链的微差。 |
| `HB-07` | `07_capstone_voice_agent_and_omni_sft.md` | 78.39 / 79.25 | 1456 / 1467 | 9 | `0` | 27 / 27 | `8.7` | 毕业级综合实战项目；需在 `L44, L95, L325` 明确提示先另存 §2.3 `phantom_rollback.py` 代码块防导入报错。 |
| **合计** | **8+8 本双语手册** | **473.55 / 476.06 KB** | **5,092 / 5,111** | **唯一 373** | **`274`** | **119 / 117** | **`8.9`** | **保持物理路径 `codes/chapters/ch00/research{,_en}` 不动以兼容 12 文件/21 处硬编码，在站点导航层升格为一级分区。** |

### 3.3 代码、音频、交互实验室、插图、静态站、PDF 与门禁工具链资产记分卡

| 资产分域 | 精确规模（真源实盘核定） | 工程可靠性 | 初学者友好度 | 核验亮点与已锁定待修项 |
| :--- | :--- | :---: | :---: | :--- |
| **教学代码与习题库 (`codes/**/*.py`)** | `177` 个受控 `.py`（`1,564` 个函数；其中 `*/core/*.py` 共 `81` 个文件 = **`58` 个核心算法模块 + `23` 个 `__init__.py`**，含 `780` 个函数），另含 `8` 份代码合规/覆盖说明 `.md`，覆盖 `338` 章内题 + `4` 附加题 = `342` 项验证卡 | **9.6 / 10** | **6.2 / 10** | **亮点**：0 语法错、0 全局随机污染（69 文件全用 `default_rng`）、0 裸 `except:`、0 外网请求、参数类型注解 **99.6%**、全部 `--json` 运行 `rc=0`。**待修**：`0` 学生填空骨架（`ISS-P1-14`）、`quickstart_demo --help` 与 `first_omni_lab --pool 0`（`ISS-P1-15`）、旧章号函数名（`ISS-P2-03`）。 |
| **音频试听资产 (`codes/chapters/ch*/audio/` + `assets/audio/real_voice/`)** | **`codes/chapters/ch*/audio/` 下 `112` 段合成机理 WAV**（跨 18 个章节目录，附 `18` 份 `MANIFEST.json`）+ **`assets/audio/real_voice/` 下 `9` 段真实人声 WAV**（附 `1` 份 `MANIFEST.json`）= **`121` 段 WAV + `19` 份清单**（正文共 `140` 处内嵌引用） | **9.7 / 10** | **7.8 / 10** | **亮点**：121/121 段 0 削波失真（0 Clipping）、同组共享归一化增益防止炸耳、SHA-256 清单 100% 匹配。**待修**：`real_voice` 仅用于 `Ch03`（`ISS-P1-18`），`16/18` 生成脚本缺 `--lang` 与改参试听标志（`ISS-P2-04`）。 |
| **浏览器交互实验室与静态导览 (`assets/readme/`)** | `6` 个内置中英双语切换的单文件离线 HTML 实验室（`lab01..06`）+ `12` 个封面/导览 SVG/HTML/脚本 = **`18` 个文件** | **9.8 / 10** | **8.7 / 10** | **亮点**：100% 零外部 CDN/字体离线自包含，WebAudio 硬限幅（`0.06/0.24`），Node.js 极端边界 Fuzzing **0 `NaN/Inf`**，内置 `①②③` 三步引导。**待修**：`lab03` 缺顶部代理模型 `implnote`（`ISS-P1-16`），`course-cover*.svg` 70.4% 文字 `<9px`（`ISS-P1-19`），13 章正文未挂接 Lab 入口（`ISS-P1-17`）。 |
| **双语插图与数据溯源 (`figures{,_en}/` + `reports/`)** | `169` ZH + `169` EN = **`338` 幅 PNG**（`99` 定量图 + `70` 概念架构图）；`99` 个单图 `figure*.json` + `2` 个聚合 JSON | **9.2 / 10** | **7.6 / 10** | **亮点**：**338/338 幅 100% 经多模态肉眼检查**，英文图 **0 未译中文泄漏**，99/99 JSON 顶层 8 键 Schema 统一、SHA-256 与 PNG 元数据 100% 闭合，`fig01/14/21/88/105/142/144/153` 达教科书出版标杆。**待修**：中英共 10 幅图文字粘连/溢框（`ISS-P1-09/10/11`）、`fig78/164` 缺 arXiv 短号消歧（`ISS-P1-12`）、24 幅仿真图缺图面徽章（`ISS-P1-13`）、`audit_figure_layout.py` 漏 `Circle`（`ISS-P1-11`）。 |
| **双语静态站 (`site/` & `site_en/`)** | `47` ZH + `47` EN = **`94` 个 HTML** | **9.1 / 10** | **7.2 / 10** | **亮点**：2/2 构建摘要零漂移，0 死链，内置双语互跳与音频播放。**待修**：`68+68=136` 处 `<ol start="2">` 编号断裂（`ISS-P1-03`）、站内搜索不索引教材正文（`ISS-P1-04`）、首页残留“00 四级数学”（`ISS-P1-01`）、顶栏缺手册与实验室一级分区（`ISS-P1-17`）。 |
| **双语出版 PDF (`dist/*.pdf`)** | `omni-lm-tutorial.pdf`（`41.45 MB`, `1,244` 页）+ `omni-lm-tutorial-en.pdf`（`39.48 MB`, `1,295` 页） | **9.5 / 10** | **8.4 / 10** | **亮点**：PDF/UA 无障碍标签完备，构建摘要零漂移，书签大纲树 `630 == 630`（L1=25, L2=156, L3=449）100% 有效无乱码。**待修**：p.2 总目录缺页码、p.33 等窄表 `"第 13\n章"` 孤字断行（`ISS-P1-20`）。 |
| **门禁脚本、测试与学术溯源 (`scripts/`, `tests/`, `SOURCES.lock.json`)** | `scripts/` 下 **`53` 个 `.py` 构建/门禁脚本** + `13` 个站点模板/翻译字典/文档 = **`66` 个自研受控文件**（宿主物理目录含 `1` 个未跟踪 `.DS_Store` 时为 `67` 个；另含 `scripts/vendor/mathjax-3.2.2/` 下 `33` 个离线公式渲染依赖，受控合计 `99` 个）；`tests/` 下 **`65` 个文件（`64` 个 `test_*.py` + `1` 个 `__init__.py`）**；`codes/chapters/ch00/SOURCES.lock.json`（`251` 仓库 SHA 锁）；`1,131` 条证据锁 | **9.7 / 10** | **5.0 / 10（对教学扩写阻力大）** | **亮点**：全量测试 100% 通过，`LICENSE` 署名与许可证分类严谨，防伪溯源业界罕见。**待修**：`style_lint --strict` 350 字/100 词硬阻断与 1,131 条绝对行号锁抑制教学写作（`ISS-P0-04`），工作区 `tmp/` 堆积 `1.50 GiB`（`ISS-P2-01`）。 |

## 4. 面向初学者的目标信息架构与循序渐进学习路径设计

### 4.1 设计总原则：“物理文件零破坏（25 章 URL 不变），认知阶梯彻底重塑”

经第 5～6 波红队对 `1,024+` 处跨章引用与 `15` 个硬编码契约测试文件的爆破半径测算，最优目标信息架构**不需要重命名或拆分现有 25 个 Markdown 文件名**（从而 100% 保护已发布的 HTML URL、PDF 书签结构与单元测试契约），而是通过 **“一扩、一卡、两桥、三轨分流、综述折叠下沉”** 五个精准架构动作，把网状交叉引用的高密度专著重塑为一条**严格单向无环（DAG）的零基础攀登阶梯**。

### 4.2 三层读者入口与三轨分流导航（替代 `README` 首屏 8 链接平铺）

在 `README{,_en}.md` 首屏与 `site{,_en}/index.html` 英雄区，将杂乱入口收敛为 **3 张角色分流卡片**：

1. **🌱 轨道 A：零基础核心主干轨（必读 14 站，约 45–60 学时）**
   - **定位**：从未做过语音/音频模型、希望从采样定理一步步亲手推通现代全模态语言模型（如 Qwen2.5/3-Omni、Moshi、GPT-4o 级架构）核心机制的初学者。
   - **严选顺序**：`00a 十分钟破冰实验` → `00 数学与信号底座（扩写版关卡 1A–1B + 最小 MDP/IS 直觉）` → `01 问题定义 + 度量衡与许可速查卡` → `02 声学前端与自监督表征` → `03 神经音频编解码器（主干节）` → `04 多流全模态架构（§4.1–4.3 主干）` → `05 核心语音识别（§5.1 + §5.2.1–5.2.2 主干）` → `06 语音合成与流匹配（主干节）` → `09 数据工程与多模态预训练` → **`11 全双工口语对话状态机（先读！）`** → **`10 SFT、偏好对齐与音频强化学习（后读！）`** → `12 Voice Agent 系统工程` → `13 流式推理服务与端侧量化` → `14 评测防伪与选型实战`。
2. **🛠️ 轨道 B：系统与算法进阶轨（选读 6 站，在主干通读后按需切入）**
   - **范围**：`04 §4.4 MoE 与混合线性注意力 Gated DeltaNet`、`05 §5.2.5–5.4 语码转换/同传/说话人日志/SOT`、`07 音频理解、推理与机理解释`、`08 音乐、音效与音画联合生成`、`15 空间音频与阵列前端桥接`、`17 音频攻防安全、潜空间水印与隐私` + `附录 A（Ch20 符号陷阱）` + `附录 B（Ch21 六级排障手册）`。
3. **🔬 轨道 C：前沿视野与 Layer-3 研究专题轨（6 站 + 8 本研究手册 `HB-00..07`）**
   - **范围**：`16 连续潜变量自回归与离散扩散音频 LM`、`18 数字人多时钟同步、Voice-GUI 与具身 Audio-VLA`、`19 临床、神经解码 ECoG 与科学声学`、`附录 C（Ch22 关卡 3 高等数学统一证明）` + 顶栏独立一级菜单直达 **`HB-00..07` 八本深度研究手册**。

### 4.3 逐章结构改造映射表（保留 / 原地扩写 / 新增桥接 / 内部主辅切分 / 导航升格）

| 目标动作类型 | 涉及具体资产 | 精确改造内容与边界控制（严守 `< 235 KB` 软上限） | 解决的核心痛点 |
| :--- | :--- | :--- | :--- |
| **1. 原地重磅扩写（+90～100 KB）** | `00_math-foundations.md`（中英同步，`51.4 KB -> ~145 KB`，余量仍达 `+90 KB`） | 保留现有节号锚点与 8 道核心题，将纯独立散文从 `44` 行扩至 `280+` 行：补齐均匀量化积分三步图解、吉布斯不等式几何切线、3 层因果空洞卷积递推、完整 $2\times 2$ 因果注意力逐格手算、GQA/KV 显存对照小账本，以及 **新增 `§0.2.6` 最小序列决策（MDP）与重要性采样（IS）直觉预备节**。 | 彻底治愈 `ISS-P0-01`，并为 `Ch07/Ch10` 提前埋下零基础 RL 概念挂钩。 |
| **2. 新增前置速查微卡（+4 KB）** | `01_problem-definition.md`（`89.1 KB -> ~93 KB`） | 在 `§1.4` 末尾新增《全书 11 项高频评测指标体感刻度尺与 `L01–L25` 四类许可证红线速查表》（提炼自 `Ch14 §14.3.4` 与 `§14.5.2`，配 1 句话体感锚点如“干净朗读 WER <3% 为人类级，RTF <1 才能实时流式”）。 | 不搬动 `Ch14` 即彻底消除 `Ch00–13` 中 `310` 次指标与 `58` 次许可代号的未定义先用（`ISS-P1-02`）。 |
| **3. 跨章解耦微桥 + 阅读顺序重排** | `10_sft-preference-and-audio-rl.md` & `11_full-duplex-dialogue.md` | 物理文件名不改；在学习路线与章首横幅明确推荐 **`Ch09 → Ch11 → Ch10 → Ch12`**；同时在 `Ch10 §10.3` 植入 25 行《Off-policy 重要性采样与组内 `ddof=0` 标准化直觉桥》，在 `Ch10 §10.5.1` 顶部植入 15 行《全双工五态与打断四物理量自包含微卡》并澄清 12-token 正文例与 10-token `E10-15` 的参数隔离。 | 零破契约测试、零外链 404，彻底消除 `Ch10 <-> Ch11` P0 依赖倒置与参数混接（`ISS-P0-02`, `ISS-P1-06`）。 |
| **4. 章内双轨切分 + 综述文献折叠下沉** | `03_neural-codecs`, `05_asr-translation`, `06_tts`, `07_audio-understanding`, `08_music-sfx` | 在章首增设 `【🌱 首遍主干必读节 vs 🔬 二遍扩展专题节】` 路线盒；将正文段内超过 3 个模型的文献罗列墙（如 `Ch03 §3.3.2` 16 个分词器、`Ch05` 105 篇论文中的非主干变体）迁入各节底部 `<details><summary>📚 流派演进与 2025–2026 模型索引</summary>` 或归口 `HB-01/02/06`；腾出的 15～25 KB 空间用于补齐双 Householder 2D 几何图解、4 秒双人重叠 PIT 矩阵手算与条件协方差直觉。 | 治愈 `ISS-P0-03`，让主干散文呼吸顺畅，同时保留 100% 文献检索价值与 `235 KB` 安全余量。 |
| **5. 站点导航升格与全章挂钩** | `site{,_en}/` 顶栏、`README{,_en}.md`、各章章首导览盒 | 保持 `codes/chapters/ch00/research{,_en}` 物理路径不动；在站点顶栏新增 `📘 研究手册 (HB-00..07)` 与 `🧪 交互实验室 (Lab 1–6)` 一级下拉菜单 + 全文检索框；补齐 7 个缺手册回链的章节与 13 个缺实验室挂钩的章节导览徽章。 | 消除入口迷宫与资产深埋（`ISS-P1-04`, `ISS-P1-17`）。 |

### 4.4 零循环依赖的先修有向无环图（Prerequisite DAG）与五道通关出口自测

```mermaid
graph TD
    S0["Stage 0: 破冰与数学信号底座<br/>00a Quickstart -> 00 Math (1A/1B + 最小MDP/IS)"]
    S1["Stage 1: 表征、离散化与多流骨架<br/>01 问题与度量速查卡 -> 02 前端/SSL -> 03 Codec (Lab1) -> 04 多流架构 (Lab2)"]
    S2["Stage 2: 单向理解与生成核心<br/>05 ASR主干 -> 06 TTS与流匹配主干 (Lab3)"]
    S3["Stage 3: 预训练、全双工与强化对齐<br/>09 数据预训练 -> 11 全双工五态机 (Lab4) -> 10 SFT与音频RL (Lab5)"]
    S4["Stage 4: 生产级系统工程闭环<br/>12 Voice Agent -> 13 流式服务与量化 (Lab6) -> 14 评测防伪与选型"]
    B1["进阶专题分支 (按需选读)<br/>05扩展(同传/日志) / 07 推理 / 08 音乐音画 / 15 空间音频 / 17 安全水印"]
    B2["前沿视野与 Layer-3 研究层<br/>16 连续与离散扩散 / 18 数字人VLA / 19 临床神经科学 / Ch22 附录C / HB-00..07"]

    S0 --> S1
    S1 --> S2
    S2 --> S3
    S3 --> S4
    S1 --> B1
    S2 --> B1
    S4 --> B1
    S3 --> B2
    S4 --> B2
```

**五道阶段通关出口自测（Stage Exit Checkpoints——不达标不急于进下一关）**：
- **出口 0（读完 `00a` + 扩写版 `00_math`）**：能不看书在纸上算出：① `16 kHz` 采样下 `9 kHz` 正弦波混叠到几 Hz；② 3 层步长 `[2, 4, 5]` 卷积的总步长与帧率；③ $2\times 2$ 下三角因果掩码注意力矩阵输出；④ 说出为什么旧策略采样的梯度估计要乘比率 $\pi_\theta/\pi_{\mathrm{old}}$。
- **出口 1（读完 `Ch01–Ch04` + `Lab 1/2`）**：能独立算出 `12.5 Hz × 8 码本 × 10 bit` 的比特率（`1.0 kbps`）、用 Delay Pattern 画出 `T=4, Q=4` 的总步数（`4+4-1=7` 步），并查表区分 `WER / PESQ / UTMOS / SIM-o` 的优劣方向与非商用传染许可证红线。
- **出口 2（读完 `Ch05–Ch06` 主干 + `Lab 3`）**：能手算 `b-o-o-k` 与 `b-o-_-o-k` 在 CTC 折叠法则下的输出差异，并用 1D 欧拉积分算完 2 步直线流匹配从噪声 $x_0$ 到目标 $x_1$ 的轨迹。
- **出口 3（读完 `Ch09 → Ch11 → Ch10` + `Lab 4/5`）**：能画出全双工五态状态机在用户打断（Barge-in）时的状态跳转与 Schmitt 双阈值防抖作用，并手算 `G=4` 小组 GRPO 在全对退化（$p=1$）时为何优势方差归零、梯度消失。
- **出口 4（读完 `Ch12–Ch14` + `Lab 6` + `附录 B`）**：能将 `800 ms` 语音交互端到端延迟拆解到 VAD/ASR/LLM TTFT/TTS 首包/WebRTC 抖动缓冲各环节，识别“幻影上下文”回滚点，并在给定显存/延迟/商用许可硬约束下用帕累托决策树选出合规技术栈。

## 5. 可复用的“初学者友好写作宪章”（Beginner Writing Charter）

> 本宪章可直接纳入仓库 `docs/editorial-charter.md` 与 `.agents/skills/` 写作门禁，作为后续所有章节扩写、修订与双语同步的强制工程标准，从制度上杜绝“写成顶会综述文献墙”与“公式无铺垫硬砸”。

### 5.1 标准章节五段式结构与篇幅配比红线

每一章必须严格遵循以下结构与配比约束（单章总体积控制在 `90 KB – 190 KB`，严守 `< 235 KB` 软上限）：

1. **章首五合一导航舱（25–35 行）**：
   - `🎯 本章解决的核心矛盾`（用 1 个生活或物理痛点提问，禁堆术语）；
   - `🧭 双轨阅读路线`（明确标注 `🌱 首遍零基础必读节` 与 `🔬 二遍进阶/综述选读节`）；
   - `🔗 先修契约与回跳锚点`（仅列真正用到的 2–4 个前置小节 `#sec-*`，严禁笼统写“需掌握第 0 章”）；
   - `🧪 免安装体验入口`（一键直达对应 `Lab 01–06` 交互实验室与本章典型 `.wav` 对比试听）；
   - `📘 Layer-3 深度延伸`（指向对应 `HB-01..07` 研究手册）。
2. **直觉破冰微实验（30–45 行，借鉴 `Ch06:37-39` 与 `Ch11:7-22` 标杆）**：在抛出任何新符号前，先用一段 **“30 秒纸笔热身或日常现象对比”** 让读者亲手感受旧方法为何失效。
3. **主干机制层层推进（占全章行数 `58% – 65%`）**：
   - **综述限流铁律**：**主干教学散文单段最多点名讲解 `2–3` 个代表模型**；凡需列举 `>= 4` 个同年变体模型时，一律沉入该小节底部的折叠资料盒 `<details><summary>📚 流派谱系与 2025–2026 扩展模型索引（选读）</summary>...</details>` 或移交 `HB-01/02/06`。
   - **段落呼吸律**：教学推理段落允许 `350–580` 汉字（英文 `100–175` 词）写透“问题 → 直觉 → 机制 → 结论”完整逻辑链，禁止为凑短段而把因果句切成无过渡电报句。
4. **工程防坑与排障微盒（每章 1–2 个，15–25 行）**：集中披露论文常隐瞒的实操陷阱（如采样率失配、文本正则器偏差、截断码率虚标、总体 vs 样本标准差）。
5. **章末通关自测清单与四级梯度练习区（折叠区行数占比控制在 `35% – 42%`）**：在进入 `E0X-01` 前先给 4～5 条“合上书能否回答”的直觉自测题。

### 5.2 零基础数学公式“五步落地法”（Zero-Jump Math Protocol）

任何带 `\tag` 的核心公式登场，必须完整走完以下五步，缺一不可：

1. **Step 1 · 痛点动机（Why）**：如果不引入这个公式，上一节的方法在哪种具体输入下会算错、爆炸或不可导？
2. **Step 2 · 几何 / 物理直觉（Intuition）**：用二维平面旋转、水桶漏水、棋盘格子或课堂打分做无公式具象映射（如双 Householder 反射必须先讲“两面夹角为 $\theta/2$ 的镜子连续反射等价于旋转 $\theta$”）。
3. **Step 3 · 正式公式与逐符号量纲字典（Formal Equation & Symbol Table）**：
   - 正文所有会被后文或习题引用的独立 `$$...$$` 定义式/定理式**必须带唯一 `\tag{章-序号}`**（仅 `<details>` 习题解答内的纯代数展开中间步免 `\tag`）；
   - 公式下方紧跟单行或微表说明每个新符号的**物理含义、张量形状（如 $\mathbb{R}^{B \times T \times D}$）与典型取值量级**，严格遵守全局 `N1–N9` 符号表。
4. **Step 4 · 最小玩具手算微例（$2\times 2$ / 4 帧 Worked Micro-Example）**：用 $T \le 4, D \le 2, G \le 4$ 的极简整数/一位小数当场走完一遍加减乘除，展示中间张量每一步的具体数字。
5. **Step 5 · 极端边界检验（Edge-Case Sanity Check）**：代入 1 个退化边界（如 $\beta_t=0$、全对 $p=1$、步长 $K=1$、静音帧能量 $0$），验证公式输出是否符合直觉。

### 5.3 术语、缩写、评测指标与许可证代号首次出现铁律

- **全称 + 直观同位语**：任何英文缩写在每章首次出现时必须写明 **`中文规范名（English Full Name, 缩写——一句话大白话作用）`**，严禁裸抛 `CISPO / TDT / EEND / PIT / OPD / min-tDCF`。
- **指标与许可零悬空**：在第 14 章之前引用任何评测指标（如 `WER / PESQ / UTMOS / SIM-o / FAD / FCDR`）或开源许可代号（`L01–L25`），若系该章首次出现，必须附上方向箭头（`↓ 越低越好` / `↑ 越高越好`）或商用属性短标（如 `L04: Apache-2.0 可商用`、`L17: CC-BY-NC 禁商用`，并链接至 `Ch01` 度量许可速查卡）。

### 5.4 手算算例与代码实验联动规范（防参数混接）

- **参数同源或显式隔离**：若正文手算示范与章末某道 `EXX-YY` 练习共享同一场景，**优先采用完全相同的输入参数集**；若正文为便于口算采用简化参数（如 `Ch10 §10.5.1` 12-token 手算 vs `E10-15` 10-token 实验），**必须在正文算例首句加粗声明“本例采用纸笔简化参数 A，章末 `EXX-YY` 采用独立实验参数 B”**，严禁混引另一套参数的中间结果。
- **统计口径显式化**：凡涉及标准差（`ddof=0` vs `ddof=1`）、对数底（$\ln$ nats vs $\log_2$ bits）、分贝功率/幅值系数（$10\log_{10}$ vs $20\log_{10}$）、梅尔刻度（HTK vs Slaney），必须在算式旁显式注明。

### 5.5 插图设计、“三句话图注脚手架”与认识论徽章标准

1. **强制认识论三分类徽章（印入 PNG 图面副标题或右上角）**：
   - 源于论文真实表格/实验点：标 **`[文献实测 · arXiv:XXXX.XXXXX]`**（同名/近似名模型必须附团队或年月短标，如 `Avatar Forcing (KAIST 2601)` vs `AvatarForcing (Kling 2603)`）；
   - 源于精确数学定理/复杂度解析式：标 **`[解析公式 / Analytical]`**；
   - 源于随机数种子/合成代理模型演化：标 **`[机理仿真 / Mechanistic Sim.]`** 或 **`[教学示意 / Illustrative]`**。
2. **中英双版防撞排版规范**：
   - 多面板并排柱状图超过 3 根柱子且模型名 `> 8` 字符时，**中英文一律强制采用双行 `\n` 折行或 `15°` 倾角**；
   - 曲线穿过文字区域时必须配置 `bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="none")`；
   - `scripts/audit_figure_layout.py` 必须同时覆盖 `(FancyBboxPatch, Rectangle, Ellipse, Circle)` 且对相邻 xtick 最小像素间隙 `< 4px` 报警。
3. **正文图注“三句话脚手架”模板**：每张图下方图注必须包含：① **先看哪**（坐标轴物理量与理想优胜象限，如左下角更优）；② **核心拐点**（哪条曲线在哪个阈值发生相变及其物理原因）；③ **边界声明**（实测基准条件或仿真简化假设）。

### 5.6 习题四级认知梯度与 HTML 列表安全书写规范

- **四级梯度配比**（每章 8–18 题）：`★ 热身核对题（20%，直接套正文公式算 1 个数）` → `★★ 单机制手算题（40%，纸笔 3 分钟可算完）` → `★★★ 改参敏感度实验题（25%，配合 CLI --mode student / --param 观察崩溃点）` → `★★★★ 跨模块工程排障题（15%，综合延迟/显存/故障码诊断）`。
- **根绝 `<ol start="2">` 的 Markdown 书写铁律**：
  1. 在 `💡 提示`、`🔑 关键一步`、`✅ 最终答案` 三个独立 `<details>` 折叠块内部，**严禁跨折叠块延续 `1. -> 2. -> 3.` 编号**；每个 `<details>` 内一律使用无序列表 `-` 或从 `1.` 独立起算；
  2. 正文有序列表 `1.` 下方若夹带独立公式块 `$$...$$` 或多段说明，**公式块与续段必须统一缩进 4 个空格**，或直接改用 `**（1）小标题**：` 段落格式，确保 Python-Markdown `sane_lists` 永不意外切断 `<ol>`。

### 5.7 中英双语同源同步（SSOT）工作流

- **主语显式复现原则**：中文长分号句切换比较基准时（如从 `12.5 Hz` 切回 `100 Hz` 梅尔谱对比 `4 tok/s` 文本），**严禁承前省略新主语**，中英文主语必须逐分句一一对应。
- **单一数据源派生**：术语表（`Ch20 §20.3` $\leftrightarrow$ `docs/glossary.md`）、第 0 章范围描述、章节推荐阅读顺序均维护单一真源配置，由脚本同步渲染双语派生页并纳入 `bilingual_triage.py` 校验。

## 6. 分阶段可执行改造路线图（Phase 0 – Phase 5）

> **总体排期与策略**：共分 **6 个有序阶段（总计约 22–28 人日，采用 10 路并行流水线可压缩至 7–9 个自然日完成）**。核心原则是 **“先松绑门禁与重定位工具（Phase 0），再摘取零风险视觉/列表/入口快赢（Phase 1），接着夯实第一公里底座与全文搜索（Phase 2），随后对高密度主干章做综述下沉与直觉增肌（Phase 3），补齐双模代码填空脚手架（Phase 4），最后双语全量构建封版（Phase 5）”**。

| 阶段 | 核心范围与具体产出文件 | 前置依赖与施工顺序 | 工作量 (`S/M/L/XL`) | 触动的测试契约文件与精确行号（源自 `RT2-S09` 对 `tests/` 全部 65 个文件［64 `test_*.py` + `__init__.py`］扫描） | 潜在风险、回滚策略与量化验收标准 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Phase 0**<br>仓库卫生与门禁解锁<br>*(Day 1)* | 1. 清理未跟踪 `tmp/`（`1.50 GiB`）并归档 `.gitignore`；<br>2. 改造 `scripts/style_lint.py` 与 `scripts/run_portable_ci.py:106-107`（硬错误保留，单段放宽至 `ZH 600字 / EN 180词 / 括号 120字` 且软告警不阻断教学段落）；<br>3. 新增 `scripts/relocate_evidence_lines.py`（基于 `reading_sha256` 自动重定位 `1,131` 条证据行号）；<br>4. 修复 `scripts/audit_figure_layout.py:357` 纳入 `Circle`。 | **无前置依赖（全路线图第 1 步）**。<br>顺序：卫生清理 → `relocate_evidence_lines.py` 单测验证 → `style_lint` 软硬解耦 → `audit_figure_layout` 补盲。 | **`M`**<br>*(1.5–2 人日)* | 仅触动 **2 个**测试文件：<br>- `tests/test_skills_and_layout_guards.py:348`（`style_lint.py --strict --en` 合成样例断言）；<br>- `tests/test_toolchain_and_manifest.py:10,29-90`（无需改硬规则断言，仅确认兼容）。<br>其余 **62 个 `test_*.py` 模块（63 个文件）0 改动**。 | **风险**：放宽软阈值后误放过真文献垃圾墙。<br>**防控**：保留“单段 `>=4` 个年份/arXiv”专项告警。<br>**验收**：模拟在 `Ch05` 顶部插入 100 行散文后，`relocate_evidence_lines.py` 1 秒内无损对齐全部 90 条行号锁，`run_portable_ci.py` 退出码 `0`。 |
| **Phase 1**<br>快赢清零：过时承诺、视觉碰撞、136 处 `<ol=2>` 与 CLI 健壮性<br>*(Day 2–3)* | 1. 清理全仓 **12 处**“第0章四级数学/流匹配”过时文案（`ISS-P1-01`）；<br>2. 修复 `Ch01:196` `625×` 漏主语（`ISS-P1-05`）、`Ch20:378` $\rho_{\mathrm{txt}}$ 双档口径与 `docs/glossary.md` 英文词条同步生成（`ISS-P1-07`）、`Ch20/22` 显式 `<a name="sec-*">`；<br>3. 修复中英 **10 幅碰撞配图**、`fig78/164` `(2601)/(2603)` 消歧与 **24 幅仿真图徽章**（`ISS-P1-09..13`）+ `course-cover*.svg` 字号 `>=10px`（`ISS-P1-19`）；<br>4. 修复 13 章共 **`68+68=136` 处 `<ol start="2">`**（`ISS-P1-03`）；<br>5. 修复 `quickstart_demo.py --help`、`first_omni_lab.py --pool` 校验（`ISS-P1-15`）与 `lab03` 顶部 `implnote`（`ISS-P1-16`）。 | 依赖 **Phase 0**（需用 `relocate_evidence_lines.py` 自动同步因修 `<ol>` 产生的微幅行号位移）。 | **`M–L`**<br>*(3–4 人日)* | 仅需运行校验（**0 个测试契约需改数字**，因未增删章节、`$$` 公式或 342 道题）：<br>- `tests/test_publication_regressions.py`<br>- `tests/test_claim_evidence.py`<br>- `tests/test_revision_evidence.py` | **风险**：重绘 PNG 更新哈希未同步图像 JSON。<br>**防控**：通过统一绘图入口同步刷新 PNG 内嵌元数据与 `figure*.json` `source_script_sha256`。<br>**验收**：`site{,_en}/` 中 `<ol start="2">` 从 `136` 降至 **`0`**；`audit_figure_layout.py` 全绿；`first_omni_lab --pool 0` 友好提示无 Traceback。 |
| **Phase 2**<br>第一公里重塑：`Ch00` 原地扩写、`Ch01` 速查卡、三轨导航与全文搜索<br>*(Day 4–6)* | 1. **原地扩写 `chapters{,_en}/00_math-foundations.md`**（`51.4 KB -> ~145 KB`：补齐积分/吉布斯/SEANet/$2\times 2$ 因果注意力手算/GQA 显存表 + 新增 `§0.2.6` 最小 MDP/IS 直觉预备节，`ISS-P0-01`）；<br>2. 在 `chapters{,_en}/01_problem-definition.md` 植入 1 页《11 项核心度量衡与 L01–L25 四类许可速查卡》（`ISS-P1-02`）；<br>3. 重构 `README{,_en}.md` 首屏三轨分流卡，在 `site{,_en}/` 顶栏升格 `HB-00..07` 与 `Lab 1–6` 一级菜单并补齐各章挂钩（`ISS-P1-17`）；<br>4. 升级静态站双模全文检索 `search_index_{zh,en}.json`（`ISS-P1-04`）。 | 依赖 **Phase 0 & Phase 1**。<br>注：`00_math` 拥有 **0 条**证据行号锁，扩写最安全！ | **`L`**<br>*(5–6 人日)* | 精准同步 **1–2 个**契约测试：<br>- 若 `00_math` 新增了编号公式：同步更新 `tests/test_edition_contracts.py:21-36` 中 `DISPLAY_COUNTS` 第 3 项 `(12, 1)`（保持 ZH==EN）；<br>- 若保持 8 道题不增删题号：`test_exercise_numeric_checks.py:23`（`342`）**零改动**。 | **风险**：全文索引 JSON 阻塞首页加载。<br>**防控**：仅在用户聚焦搜索框或打开搜索页时异步 `fetch` 懒加载 `search_index_{zh,en}.json`。<br>**验收**：`00_math` 纯解释散文 `>= 260` 行，字节 `< 165 KB`；站内搜索任意术语秒回对应章节锚点。 |
| **Phase 3**<br>主干高密度章减负增肌：`Ch10/11` 解耦与 `Ch03/04/05/06/07/08` 综述下沉<br>*(Day 7–11)* | 1. **`Ch10` & `Ch11` 方案 α 解耦**（`ISS-P0-02`, `ISS-P1-06`）：在学习路线设 `Ch09 -> Ch11 -> Ch10 -> Ch12`；在 `Ch10 §10.3` 补 25 行 RL/IS/`ddof=0` 微桥，在 `§10.5.1` 补 15 行五态机/FCDR 自包含卡并隔离 12-token 正文例与 `E10-15` 参数；<br>2. **`Ch04:539`（EN `L520`）** 补 `\tag{4-27a}` 与 2D 秩-1 擦除直觉例（`ISS-P1-08`）；<br>3. **`Ch03 / Ch05 / Ch06 / Ch07 / Ch08` 双轨切分与综述折叠下沉**（`ISS-P0-03`）：长尾模型名录移入节末 `<details>` 索引盒或 `HB-01/02`，腾出空间补齐双 Householder 2D 几何图解、`Ch05 §5.4.2` 双人重叠 PIT 矩阵手算与 `Ch06:314` 条件协方差直觉；<br>4. 在 `Ch06 / Ch11 / Ch17` 增补 `real_voice` 真实人声试听对照（`ISS-P1-18`）。 | 依赖 **Phase 0–2**。<br>每改完一章立即运行 `relocate_evidence_lines.py` + `bilingual_triage.py`。 | **`XL`**<br>*(8–10 人日)* | 精准同步：<br>- `tests/test_edition_contracts.py:21-36`（更新 `ch04` 等新增 `\tag` 后的 `DISPLAY_COUNTS` 元组）；<br>- `reports/paper_readings.tsv` & `claim_readings.json`（由重定位脚本自动刷新行号，0 手工算行号）；<br>- `tests/test_revision_handbooks.py`（若音频引用计数有断言）。 | **风险**：将正文模型移入 `<details>` 折叠盒时误删了 `paper_readings.tsv` 锁定的实测句子导致 SHA-256 变化。<br>**防控**：移动段落时**原句一字不改**整段移入 `<details>`，`relocate_evidence_lines.py` 即可 100% 原哈希匹配新行号！<br>**验收**：主干散文单段模型点名 `<=3` 个，全部 25 章 `< 195 KB`，`review_evidence.py --check` 100% 绿灯。 |
| **Phase 4**<br>动手闭环升级：双模代码填空脚手架、音频 `--lang`/改参试听与 `HB-07` 指引<br>*(Day 12–14)* | 1. 新增旁路学生填空目录 `codes/chapters/ch00..19/student/`（每章 2–3 道核心填空模板，共约 45–50 个精选动手微实验），扩展 `cli_runner.py` 支持 `--mode {ref,student}` 与 `--check-student` 形状/数值对比诊断（`ISS-P1-14`）；<br>2. 为其余 16 个 `generate_ch*_audio.py` 补齐 `--lang {zh,en}` 及 `ch00/ch03` `--custom-q/--custom-sr` `/tmp` 试听导出（`ISS-P2-04`），重命名旧章号函数并保留兼容别名（`ISS-P2-03`, `ISS-P2-05`）；<br>3. 补齐 `HB-07:44,95,325` 另存/导入指引（`ISS-P2-06`）。 | 依赖 **Phase 2–3**（填空题公式号与定稿正文对齐）。 | **`L`**<br>*(4–5 人日)* | **既有 64 个 `test_*.py` 模块（65 个 `tests/` 文件）0 破坏**（默认 `--mode ref` 走原 `core/*.py`）！<br>- 新增 `tests/test_student_stubs.py`（验证所有 `student/` 模板可导入，且注入参考解后 `--check-student` 100% 通过）。 | **风险**：学生模板与参考解随时间漂移。<br>**防控**：`test_student_stubs.py` 在 CI 中双向锁定签名与 Oracle 输出。<br>**验收**：初学者改错一行代码时收到中文/英文精确公式与维度提示；全套 `unittest` 全绿。 |
| **Phase 5**<br>双语全量构建、PDF 目录页码精排与终审红队封版<br>*(Day 15–16)* | 1. 升级 `scripts/build_pdf.py` 为第 2 页总目录渲染精确页码，消除窄列表格 `"第 XX\n章"` 孤字断行（`ISS-P1-20`）；<br>2. 全量重跑中英 338 幅图、`site/` + `site_en/` 94 个网页、`dist/omni-lm-tutorial{,-en}.pdf` 两卷 PDF 及 4 项构建 Digest；<br>3. 执行 `scripts/run_portable_ci.py` 全套门禁 + 独立红队抽样盲测。 | 依赖 **Phase 0–4 全部合入**。 | **`M`**<br>*(2 人日)* | 全套 **64 + 1 = 65 个 `test_*.py` 模块（`tests/` 共 66 个文件）** + `quality_check{,_en}.py` + `review_evidence.py` + `review_benchmark_cells.py` + `audit_figure_layout.py` 全量回归。 | **回滚机制**：每个 Phase 独立 Git 分支与 Tag，任一构建摘要或 PDF 页数/体积异常（严守 `< 50 MiB`）可单阶段原子回滚。<br>**验收**：4/4 构建 Digest 零漂移，0 死链，0 `<ol start="2">`，0 图面碰撞，PDF 目录页码完备。 |

## 7. 资源与并行生产策略（Resource & Parallel Production Strategy）

为在不破坏现有严密学术防伪体系的前提下高效落地上述 6 个阶段，建议直接复用本次审查验证成熟的 **“1 个主控架构师 + 10 路满额并行执行槽（10-Slot Parallel Production Pipeline）”** 协同机制：

1. **严格文件互斥分片（Zero-Conflict File Ownership）**：
   - **禁止两个并行工作槽同时编辑同一份 `.md` 或同一个绘图脚本**（如 `make_quant_part1.py`、`make_quant_part2.py`、`figure_en_translations.json` 必须按单脚本独占派发，或先将大绘图脚本按章节拆成子模块后再并行）。
   - **推荐 10 槽并发编组（以 Phase 2–3 核心攻坚为例）**：
     - `Slot 01`：`00_math-foundations.md`（ZH+EN 同槽双语同写，从根源杜绝中英主语/步骤漂移！）；
     - `Slot 02`：`01_problem-definition.md`（速查卡 + `L196` 修复，ZH+EN）+ `docs/glossary.md` 单源生成器；
     - `Slot 03`：`03_neural-codecs-tokenizers.md`（双 Householder 几何直觉 + `§3.3.2` 折叠下沉，ZH+EN）；
     - `Slot 04`：`04_multistream-omni-architectures.md`（`\tag{4-27a}` + 2D 秩-1 擦除直觉，ZH+EN）；
     - `Slot 05`：`05_asr-translation-speaker.md`（双轨地图 + 105 篇综述折叠下沉 + PIT 手算展开，ZH+EN）；
     - `Slot 06`：`06_tts-speech-generation.md`（协方差直觉 + NAR 折叠 + `real_voice` 挂接，ZH+EN）；
     - `Slot 07`：`07_audio-understanding` & `08_music-sfx`（文献折叠 + 首次 `Lxx` 许可短标，ZH+EN）；
     - `Slot 08`：`10_sft-preference-and-audio-rl.md` & `11_full-duplex`（RL 三问微桥 + 五态机微卡 + 参数隔离，ZH+EN）；
     - `Slot 09`：图表脚本精修槽（`make_quant_part1/2.py` + `concept_part1/2/4/5.py` + `figure_en_translations.json` + 24 图仿真徽章）；
     - `Slot 10`：静态站全文检索、顶栏 `HB/Lab` 导航升级与 `build_pdf.py` 目录页码精排槽。
2. **“同槽双语同写 + 集中流水线重定位”防冲撞协议**：
   - 各章节工作槽**只修改各自独占的 `chapters/XX_*.md` 与 `chapters_en/XX_*.md`**，**禁止并行工作槽各自直接改写共享全局文件**（`reports/paper_readings.tsv`、`reports/claim_readings.json`、`tests/test_edition_contracts.py`、`scripts/book_manifest.json`）。
   - 每波 10 个章节槽全部合入后，由**主控架构师单点串行运行一次**：`python3 scripts/relocate_evidence_lines.py --apply` → 刷新全局证据行号 → 更新 `DISPLAY_COUNTS` → 触发 `run_portable_ci.py`，彻底消除 TSV/JSON 合并冲突！
3. **跨槽位独立红队准出关卡（Cross-Slot Red-Team Gate）**：
   - 延续本次审查铁律：**任何工作槽不得验收自己编写的章节或重绘的配图**。
   - 每完成一个 Phase，轮换 10 个并发槽执行跨槽位只读检查（包含 `view_file` 逐张肉眼复核重绘后的中英 PNG + 模拟零基础读者盲算新增手算例），只有当红队轮确认 **0 新增 P0/P1、0 算术漂移、0 证据锁丢失** 时方可打 Tag 进入下一 Phase。

## 8. 覆盖账本与子智能体调度审计日志（Coverage Ledger & Dispatch Log）

### 8.1 复现口径与勘误说明（Reproducible Counting Methodology & Errata）

为确保全仓每一项资产统计在任何宿主终端均可 100% 确定性复现，现统一以 **`git ls-files`（Git 索引受控正式资产）** 作为唯一主口径，同时显式列出本地工作区未跟踪/忽略文件的排除规则，并对初版报告中的 3 处口径偏差予以勘误归档：

1. **三项勘误与精确归属更正**：
   - **勘误 1（音频 WAV 路径归属）**：全仓 `121` 段受控 `.wav` 分属两处独立目录——**`112` 段合成机理 WAV 实际位于 `codes/chapters/ch*/audio/*.wav`**（跨 `ch00, ch02..ch13, ch15..ch19` 共 18 个章节目录，每目录各附 `1` 份 `MANIFEST.json`，共 `18` 份清单）；**`assets/audio/` 下仅含 `assets/audio/real_voice/` 的 `9` 段真实人声对照 WAV**（`rv_001..003_{20,50,80}.wav`）与 `1` 份 `MANIFEST.json`（共 `10` 个受控文件）。初版第 3.3/8.1 节曾将 `112+9` 笼统挂在 `assets/audio/` 名下，现已全篇更正。
   - **勘误 2（`scripts/` 脚本数与 `vendor` 拆分）**：`git ls-files scripts/` 共返回 `99` 个受控文件，但其中 **`33` 个是内嵌的第三方离线公式渲染库 `scripts/vendor/mathjax-3.2.2/`**（`23` 个 `.woff` 字体 + `10` 个 JS/JSON/协议文件）。排除 `scripts/vendor/` 后，**自研受控文件精确为 `66` 个**（宿主物理目录因多 `1` 个未跟踪的 `scripts/.DS_Store`，执行未过滤 `.DS_Store` 的 `find` 时显示为 **`67` 个**），具体由 **`53` 个 `.py` 构建/绘图/门禁脚本**（顶层 `51` 个含 `__init__.py` + `course_home{,_en}/export_portable.py` 2 个）与 **`13` 个非 `.py` 模板/配置/文档**（`book_manifest.json`、`figure_en_translations.json`、`4` 个 `.js`、`3` 个 `.html`、`2` 个 `.css`、`2` 个 `README*.md`）组成。初版将含 `vendor` 在内的 `99` 个文件统称为“99 个构建/门禁脚本”属口径失准，现已全篇更正为“`53` 个 Python 脚本 / `66` 个自研受控文件（含 `33` 个 `vendor` 依赖合计 `99` 个）”。
   - **勘误 3（正式受控资产总数 `1,157` vs 初版工作区扫描 `1,163`，及细项内部构成）**：`git ls-files | wc -l` 的精确受控资产总数为 **`1,157`**。初版基线物理扫描得出 `1,163`（只读镜像 `1,161`），是因为在排除 `.git/`、`.venv/`、`__pycache__/`、`tmp/` 与 `.DS_Store` 后，多计入了宿主工作区 `6` 个未受控本地运行态文件（`dist/.publication.lock` `1` 个 + `.dsh-meow/*` `5` 个：`1,157 + 1 + 5 = 1,163`）。同时明确细项构成：`tests/` 下 `65` 个受控文件 = **`64` 个 `test_*.py` 测试模块 + `1` 个 `tests/__init__.py`**；`codes/` 下 `81` 个 `*/core/*.py` = **`58` 个核心算法模块 + `23` 个 `core/__init__.py`**。
2. **宿主终端一键复现命令与排除规则**（在仓库根目录执行，均不修改任何文件）：
   - **正式受控总资产（`= 1157`）**：`git ls-files | wc -l`
   - **音频分路径核对（`= 112` 与 `= 9`）**：`git ls-files 'codes/chapters/*/audio/*.wav' | wc -l` 与 `git ls-files 'assets/audio/**/*.wav' | wc -l`
   - **`scripts/` 分层核对（受控自研 `= 66`、Python 脚本 `= 53`、`vendor` `= 33`；宿主物理非缓存非 vendor 含 `.DS_Store` `= 67`）**：
     - `git ls-files scripts/ | grep -v '^scripts/vendor/' | wc -l`（输出 `66`）
     - `git ls-files 'scripts/*.py' 'scripts/**/*.py' | grep -v '^scripts/vendor/' | wc -l`（输出 `53`）
     - `git ls-files scripts/vendor/ | wc -l`（输出 `33`）
     - `find scripts -path scripts/vendor -prune -o -name __pycache__ -prune -o -type f -print | wc -l`（宿主含 `scripts/.DS_Store` 输出 `67`；追加 `-not -name .DS_Store` 输出 `66`）
   - **`codes/` 全量无重叠核对（`= 431`）**：`git ls-files codes/ | wc -l`（`= 177 [.py] + 112 [.wav] + 18 [audio MANIFEST.json] + 99 [figure*.json] + 16 [research{,_en}/*.md] + 8 [说明 .md] + 1 [SOURCES.lock.json]`；其中 `git ls-files 'codes/**/core/*.py' | wc -l` 输出 `81`，追加 `| grep -v '__init__\.py$'` 输出 `58`）
   - **其余受控目录核对**：`git ls-files chapters/ chapters_en/ | wc -l` (`50`)；`git ls-files assets/readme/ | wc -l` (`18`)；`git ls-files figures/ figures_en/ | wc -l` (`338`)；`git ls-files site/ site_en/ | wc -l` (`94`)；`git ls-files dist/ | wc -l` (`2`)；`git ls-files reports/ | wc -l` (`13`，不含本新建未跟踪审查报告)；`git ls-files docs/ | wc -l` (`17`)；`git ls-files tests/ | wc -l` (`65` = `64` `test_*.py` + `1` `__init__.py`)；`git ls-files .agents/ .github/ | wc -l` (`6 + 3 = 9`)；根目录受控文件 `git ls-files | grep -v '/' | wc -l` (`11`)。
   - **排除的非受控工作区噪声清单**：`.git/`、`.venv/`、Python 字节码缓存 `__pycache__/`（宿主 `289` 个 `.pyc`）、macOS 桌面元数据 `.DS_Store`（工作区 `4` 个 + `tmp/` 内 `2` 个）、本地代理缓存 `.dsh-meow/`（`5` 个文件）、构建锁 `dist/.publication.lock`（`1` 个文件）及历史草稿缓存目录 `tmp/`（`5,846` 个物理文件，含 `2` 个 `.DS_Store`，总计 `1,610,021,425 B ≈ 1.50 GiB`）。

### 8.2 全仓 `1,157` 项受控正式资产无重叠 100.0% 覆盖对账总表

> 下表严格构成 `git ls-files` 全部 **`1,157` 个受控正式文件** 的互斥完备划分（各项之和精确等于 `1,157`，零重计、零漏计）：

| 资产目录与精确路径分域 | Git 受控文件数（无重叠互斥口径） | 覆盖波次与负责子智能体 | 核验深度与方法 | 残余盲区 |
| :--- | :---: | :--- | :--- | :---: |
| **中文教材章节 (`chapters/*.md`)** | `25` | `W1`, `L1-S01..07`, `L3-S01/02`, `RT-S01..05`, `RT2-S01/02/05/06/08/10` | 25/25 全文精读 + 公式/表格/arXiv/先修 DAG/习题 100% 机器对账 + 跨槽红队复算 | **`0`** |
| **英文教材章节 (`chapters_en/*.md`)** | `25` | `L1-S01..07`, `L3-S01`, `RT-S01..05`, `RT2-S01/02/05/06/08/10` | 25/25 双语段落/主语/公式 `\tag`/338 道题数值对称性全量核验 | **`0`** |
| **高级研究手册 (`codes/chapters/ch00/research{,_en}/*.md`)** | `16` (`8+8`) | `L1-S08`, `L3-S10`, `RT-S05`, `RT2-S01/06/08` | 16/16 全文与入链频次、274 条证据行号锁、`HB-07` 脚本依赖全量审计 | **`0`** |
| **教学代码、习题与音频生成脚本 (`codes/**/*.py`)** | `177`（含 `81` 个 `core/*.py` = `58` 算法模块 + `23` `__init__.py`） | `L2-S01/02/05`, `RT-S09`, `RT2-S01/02/05/07` | 177/177 全量 AST 安全/随机种子/类型注解扫描 + 全部章节 CLI `--json` 实跑对账 | **`0`** |
| **代码区说明文档与上游锁文件 (`codes/**/*.md` 非手册 + `SOURCES.lock.json`)** | `9`（`8` 份 `README/COVERAGE/THIRD_PARTY` `.md` + `1` 份 `SOURCES.lock.json`） | `L1-S08`, `L3-S09`, `RT2-S09` | `251/251` 上游仓库 40 位 Commit SHA 锁定、许可证与代码覆盖率声明核验 | **`0`** |
| **章节合成音频与清单 (`codes/chapters/ch*/audio/*.{wav,json}`)** | `130`（`112` 段合成 `.wav` + `18` 份 `MANIFEST.json`） | `L2-S05`, `L3-S10` | 112/112 段峰值零削波、采样率、组内增益对齐、SHA-256 清单与正文引用核验 | **`0`** |
| **真实人声对照音频与清单 (`assets/audio/real_voice/*`)** | `10`（`9` 段真实人声 `.wav` + `1` 份 `MANIFEST.json`） | `L2-S05`, `L3-S10` | 9/9 段真实人声响度/无削波/SHA-256 清单核验及跨章试听锚点覆盖度审计 | **`0`** |
| **交互实验室与导览静态资产 (`assets/readme/**`)** | `18`（`6` 个双语 Lab HTML + `12` 个导览 HTML/SVG/`.mjs`/`.md`） | `L2-S04`, `RT-S08`, `RT2-S03` | 6 个双语 Lab 源码 + Node.js 57 组极端边界滑块 Fuzzing + 封面/对比 SVG 字号与离线审计 | **`0`** |
| **中文插图 (`figures/*.png`)** | `169` | `L2-S06/07/08`, `L3-S04/05/06/07` | **169/169（100.0%）全部调用多模态视觉工具亲眼逐张目检** + 生成脚本源码定位 | **`0`** |
| **英文插图 (`figures_en/*.png`)** | `169` | `L2-S06/07/08`, `L3-S04/05/06/07`, `RT-S06/07/08`, `RT2-S04` | **169/169（100.0%）全部调用多模态视觉工具亲眼逐张目检** + 5 张疑点图二次独立复核 | **`0`** |
| **单图定量数据报告 (`codes/chapters/*/reports/figure*.json`)** | `99` | `L2-S06/07`, `RT2-S04` | 99/99 顶层 8 键 Schema 统一性、零 `NaN/Inf`、与中英 PNG 及脚本 SHA-256 闭合核验 | **`0`** |
| **顶层质检证据与汇总台账 (`reports/**`)** | `13`（`9` 个 `.json` 含 `snapshots/2026-12.json` + `4` 个 `.tsv`） | `L1-S10`, `L3-S08/10`, `RT-S10`, `RT2-S04/08` | `1,131` 条证据锁（`863+176+92`）100% 映射闭合、基准溯源与双语审读台账全检 | **`0`** |
| **双语静态站 (`site/*.html` & `site_en/*.html`)** | `94` (`47+47`) | `L2-S09`, `L3-S01`, `RT-S05/10`, `RT2-S01` | 94/94 死链/锚点/`<ol start="2">`（68+68 处）/搜索索引/构建 Digest 全检 | **`0`** |
| **双语出版 PDF (`dist/*.pdf`)** | `2`（合计 `2,539` 页） | `L2-S09`, `L3-S09`, `RT2-S06` | 两卷 PDF 构建 Digest、630+630 条书签大纲树解析 + 关键页渲染视觉抽检 | **`0`** |
| **自研构建/门禁脚本与站点模板 (`scripts/` 排除 `vendor/`)** | `66`（**`53` 个 `.py` 脚本** + `13` 个 HTML/CSS/JS/JSON/MD；宿主含 `.DS_Store` 时物理数为 `67`） | `L2-S10`, `L3-S09`, `RT-S10`, `RT2-S10` | `style_lint.py`、`quality_check{,_en}.py`、`build_site{,_en}.py`、`build_pdf.py`、`audit_figure_layout.py` 等全检 | **`0`** |
| **内嵌离线公式渲染依赖 (`scripts/vendor/mathjax-3.2.2/**`)** | `33`（`23` 个 `.woff` 字体 + `10` 个 JS/JSON/许可证文件） | `L2-S09/10` | 验证离线公式渲染完整性、许可证合规与零外部 CDN 依赖 | **`0`** |
| **自动化测试套件 (`tests/*.py`)** | `65`（`64` 个 `test_*.py` 测试模块 + `1` 个 `__init__.py`） | `L2-S03`, `L3-S03`, `RT-S10`, `RT2-S09` | 64/64 测试模块全量实跑通过 + 65/65 文件硬编码契约爆炸半径扫描 | **`0`** |
| **项目治理文档 (`docs/*.md`)** | `17` | `L1-S09`, `RT-S02`, `RT2-S01` | 学习路径、双语术语表、勘误、发布校验与音频/配图规范全检 | **`0`** |
| **CI 工作流、技能与根目录受控配置 (`.github/`, `.agents/`, `<root>`)** | `20`（`.github/workflows` `3` + `.agents/skills` `6` + 根文件 `11`） | `L1-S08/09`, `L2-S10`, `RT2-S10` | `AGENTS{,_EN}.md`、`README{,_EN}.md`、`LICENSE*`、`pyproject.toml`、`.gitignore` 与 CI 门禁全检 | **`0`** |
| **Git 受控正式资产总计（`git ls-files`）** | **`1,157`**（`25+25+16+177+9+130+10+18+169+169+99+13+94+2+66+33+65+17+20`） | **6 波 × 10 并发 = 60 子智能体轮次** | **受控正式资产 100.0% 无重叠闭合，终轮红队新增 P0/P1 = `0`** | **`0`** |
| *附：工作区未跟踪本地临时/运行态文件（非受控）* | *`tmp/` `5,846`（`1.50 GiB`）+ `__pycache__/` `289` + `.dsh-meow/` `5` + `.publication.lock` `1` + 工作区 `.DS_Store` `4`* | *基线清点 + `L2-S10` + `RT2-S10` + 宿主终审复核* | *全量盘点体积与 `git status`（仅预存 `M .gitignore`），确认审查全程零污染并列入 `ISS-P2-01` 清理* | **`0`** |

### 8.3 并发上限实证校准与 6 波 × 10 路（共 60 轮次）子智能体调度完整审计日志

- **并发上限实证记录**：在第 1 波启动时，主控架构师一次性并发请求 `16` 个子智能体槽位；运行环境精确放行前 **10 个并行子智能体槽位**，第 `11～16` 个调用返回硬性配额边界错误 `Maximum of 10 parallel conversations per turn exceeded (attempted #11)`。据此确认当前运行时**最大真实并行子智能体上限 = `10`**。
- **100% 满并发调度与环境隔离限制如实披露**：自第 1 波至第 6 波，**每一波均严格跑满 10/10（100% 满额并发），零串行冒充并行**。第 1 波中发现子智能体运行于隔离云端沙箱（无法直接挂载宿主 macOS 目录，`W1-S07` 如实上报 `0/6` 未挂载，其余 9 槽定位到云端 `2026-12-09` 历史快照 `0b8a421` 并意外收获了极其珍贵的 `12-09 vs 12-19` 第 0 章截肢取证对比）；主控随即通过只读归档通道将宿主最新真源（`HEAD f02cb94`，包含全部 `1,157` 个 Git 受控正式文件，`chmod -R a-w` 物理锁死只读权限）100% 镜像至共享只读检验区，并在第 2～6 波（共 50 个满并发轮次：3 波实质全量审查 + 2 波跨槽位独立红队证伪封口）对最新真源完成了 100% 闭环验证。

| 波次与性质 | 子代理编号 | 独占职责分片 | 实查资产量 | 核心产出 / 关键证伪与工具限制记录 | 状态 |
| :--- | :---: | :--- | :---: | :--- | :---: |
| **第 1 波**<br>并发上限标定与历史快照取证<br>*(10/10 满并发)* | `W1-S01` | 历史快照 `Ch00–02` 基线取证 | 6 章 + 入口 | 捕获 `2026-12-09` 版第 0 章（`170.4 KB / 1,575 行`）完整四关卡原貌，成为后续定位第 0 章过度截肢的关键对照物。 | 闭合 |
| 第 1 波 | `W1-S02` | 历史快照 `Ch03–05` 基线取证 | 6 章 | 建立编解码、多流架构与 ASR 演进前基线体积与结构参照。 | 闭合 |
| 第 1 波 | `W1-S03` | 历史快照 `Ch06–08` 基线取证 | 6 章 | 建立 TTS、音频推理与音乐生成章节改版前对照基线。 | 闭合 |
| 第 1 波 | `W1-S04` | 历史快照全双工/生成章节取证 | 4 章 | 锁定重排前旧章号（全双工原在 Ch09/10，RL 原在 Ch11），解释了 `fig56/57/58_ch11_*` 历史成因。 | 闭合 |
| 第 1 波 | `W1-S05` | 历史快照系统与评测章节取证 | 6 章 | 识别评测指标滞后定义的历史脉络。 | 闭合 |
| 第 1 波 | `W1-S06` | 历史快照前沿与附录章节取证 | 8 章 | 发现原独立语码转换章合并入 `Ch05 §5.2.5` 的结构变迁轨迹。 | 闭合 |
| 第 1 波 | `W1-S07` | 宿主路径连通性探测 | `0/6`（环境隔离） | **如实记录限制**：隔离沙箱无宿主 `/Users/...` 挂载权限；触发主控建立包含全部 `1,157` 个受控正式文件的只读真源镜像并在第 2 波重派全覆盖。 | 已重派闭合 |
| 第 1 波 | `W1-S08` | 历史代码与测试结构基线 | 代码树抽检 | 摸清 `cli_runner.py` 与 `core/*.py` 组织规范。 | 闭合 |
| 第 1 波 | `W1-S09` | 历史绘图与构建脚本基线 | 脚本树抽检 | 定位 `make_quant_part1/2.py` 与 `concept_part1..5.py` 双语渲染架构。 | 闭合 |
| 第 1 波 | `W1-S10` | 历史治理与门禁脚本基线 | 治理配置 | 识别 `style_lint.py` 与 `quality_check.py` 核心门禁入口。 | 闭合 |
| **第 2 波**<br>实质审查 Round 1-Live（全文本与文档真源）<br>*(10/10 满并发)* | `L1-S01` | 最新真源 `00_overview`, `00a`, `00_math`, `01`, `02`（ZH+EN 10 文件） | 10 章 | **首擒 P0-01**：锁定 `00_math` 缩水至 `52.6 KB`、`§0.2.4` 仅剩十余行却考 `E00-08`、以及 `Ch01:196` `625×` 主语缺失。 | 闭合 |
| 第 2 波 | `L1-S02` | 最新真源 `Ch03–06`（ZH+EN 8 文件） | 8 章 | 检出 `Ch03 §3.3.2` 分词器密集堆砌、`Ch04:539` DeltaNet 结合律漏 `\tag`、`Ch05` 105 篇 arXiv 综述过载。 | 闭合 |
| 第 2 波 | `L1-S03` | 最新真源 `Ch07–09`（ZH+EN 6 文件） | 6 章 | 检出 `Ch07 §7.4` 前置黑箱调用 RLVR/GRPO、`Ch08` 25 处未定义 `Lxx` 许可代号，确认 `Ch09` 篇幅配比标杆。 | 闭合 |
| 第 2 波 | `L1-S04` | 最新真源 `Ch10–12`（ZH+EN 6 文件） | 6 章 | **首擒 P0-02**：锁定 `Ch10 §10.5.1` 引用未学的 `Ch11` 五态机提前推导 DuplexPO/FCDR 及全文 0 次解释 MDP。 | 闭合 |
| 第 2 波 | `L1-S05` | 最新真源 `Ch13–16`（ZH+EN 8 文件） | 8 章 | 核查解耦推理、评测红线、空间音频与连续/离散扩散双语一致性。 | 闭合 |
| 第 2 波 | `L1-S06` | 最新真源 `Ch17–19`（ZH+EN 6 文件） | 6 章 | 审计攻防水印、数字人多时钟与跨学科选修章定位，统计前置未定义指标频次。 | 闭合 |
| 第 2 波 | `L1-S07` | 最新真源附录 `Ch20–22`（ZH+EN 6 文件） | 6 章 | 检出 `Ch20:378` vs `L145` 文本回放比 `15%–30%` vs `~50%` 口径不一及 `Ch20` 通俗类比亮点。 | 闭合 |
| 第 2 波 | `L1-S08` | 全部 16 本研究手册 `HB-00..07` + `SOURCES.lock.json` + 根许可证 | 20 文件 | 验证 `251/251` 仓库 40 位 SHA 锁定、`LICENSE` 署名合规，发现 `HB-07` 脚本导入提示缺口与手册深埋问题。 | 闭合 |
| 第 2 波 | `L1-S09` | 根目录 `README{,_EN}`、`AGENTS{,_EN}` 及 `docs/` 全部 17 个文档 | 21 文件 | 检出 `README` 首屏 8 入口过载、`learning-path.md` Day-1 术语抢跑、`docs/glossary.md:312-318` 英文空壳。 | 闭合 |
| 第 2 波 | `L1-S10` | `reports/` 全部 13 个顶层台账与快照文件 | 13 文件 | 摸清 `paper_readings.tsv`、`catalog_readings.tsv` 与 `claim_readings.json` 证据锁总体规模。 | 闭合 |
| **第 3 波**<br>实质审查 Round 2-Live（代码/音频/图/站/PDF/CI）<br>*(10/10 满并发)* | `L2-S01` | `codes/chapters/ch00..09` 教学代码与 CLI 实跑 | ~90 `.py` | 发现 `quickstart_demo --help` 被忽略、`first_omni_lab --pool 0/-2` 崩溃及 0 个学生填空骨架。 | 闭合 |
| 第 3 波 | `L2-S02` | `codes/chapters/ch10..19` & 附录代码与 CLI 实跑 | ~87 `.py` | 验证后半部章节实验全部零 GPU 可跑通，识别旧章号函数残留。 | 闭合 |
| 第 3 波 | `L2-S03` | `tests/` 65 个文件（64 个 `test_*.py` + `__init__.py`）静态审计与分批实跑 | 65 文件 | 定位 `DISPLAY_COUNTS`、`len==25` 等硬编码结构锁。 | 闭合 |
| 第 3 波 | `L2-S04` | `assets/readme/` 6 大交互实验室与 12 个导览/封面静态文件 | 18 文件 | 检出 `lab03` 缺顶部代理模型免责框、`course-cover*.svg` 81/115 文字 `<9px`。 | 闭合 |
| 第 3 波 | `L2-S05` | `codes/chapters/ch*/audio/` 112 段合成 WAV + `assets/audio/real_voice/` 9 段真实 WAV（附 19 份清单）与 18 个音频生成脚本 | 158 文件 | 验证 121/121 段 0 削波与增益归一化，检出 `16/18` 生成器无 `--lang` 且 `real_voice` 仅用于 `Ch03`。 | 闭合 |
| 第 3 波 | `L2-S06` | `make_quant_part1.py` 及首批 24 张 PNG 多模态目检 | 25 文件 | 完成首批定量图目检并提出仿真标签问题（后经 `RT-S06` 精确校准至 8 幅）。 | 闭合 |
| 第 3 波 | `L2-S07` | `make_quant_part2.py` 及首批 36 张 PNG 多模态目检 | 37 文件 | 检出 `fig48(b)/49(b)/61(c)/75(a)` 中文粘连与 `fig45_en(b)` 溢框（所报 `fig164` 重复点后经 `RT-S07` 证伪纠偏）。 | 闭合 |
| 第 3 波 | `L2-S08` | `concept_part1..5.py` 及首批 40 张概念图多模态目检 | 46 文件 | 检出 `fig93` `S∪M∪E`、`fig101` 贴边、`fig109` 压线及 `audit_figure_layout.py` 漏 `Circle`。 | 闭合 |
| 第 3 波 | `L2-S09` | `site{,_en}/` 94 个 HTML 与 `dist/*.pdf` 2 卷 PDF | 96 文件 | **首擒 P1-03/04**：检出 `68+68=136` 处 `<ol start="2">`、站内搜索不索引教材正文、4/4 构建 Digest 零漂移。 | 闭合 |
| 第 3 波 | `L2-S10` | `scripts/` 66 个自研文件（53 个 `.py` 脚本 + 13 个模板/配置）+ 33 个 `vendor` 依赖、`.github/workflows/`（3）、`.agents/skills/`（6） | 108 文件 | **首擒 P0-04**：查明 `run_portable_ci.py:106-107` `style_lint --strict` 导致 44.7% 英文短碎段及行号锁机制。 | 闭合 |
| **第 4 波**<br>实质审查 Round 3-Live（全量补盲与169中文图100%目检）<br>*(10/10 满并发)* | `L3-S01` | 136 处 `<ol start="2">` 源码行号映射与全书未编号 `$$` 清点 | 50 章 + 94 HTML | 将 `<ol start="2">` 精确拆解为 46 处 `<details>` 习题断裂 + 22 处正文公式打断，确认 `526` `\tag` 双语 100% 对称。 | 闭合 |
| 第 4 波 | `L3-S02` | 全书 25 章跨章依赖矩阵、arXiv 密度与散文占比量化 | 25 章 | 测出习题行占全书 `45.0%`、唯一 arXiv `823` 篇、`Ch05` 密度 `14.36`/百行及 `310` 次指标前置未定义使用。 | 闭合 |
| 第 4 波 | `L3-S03` | `tests/` 全部 64 个 `test_*.py` 模块（共 65 文件）完整端到端运行验证 | 65 文件 | 实跑全部单元测试 100% PASS，记录各测试耗时与契约边界。 | 闭合 |
| 第 4 波 | `L3-S04` | 补齐 `fig01..44` 剩余 32 张中文图 + 12 张英文图 `view_file` 目检 | 45 文件 | **达成 `part1` 中文图 100% 目检**：新捕获 `fig07(b)`、`fig25(a)`、`fig33(b)`、`fig34(b)` 4 处中文标签碰撞，并指出 `fig37-44` 已含机理仿真标题。 | 闭合 |
| 第 4 波 | `L3-S05` | 补齐 `fig45..88,155..168` 剩余中文定量图 + 重点英文图目检 | 44 文件 | **达成 `part2` 中文图 100% 目检**：核实全部后半部中文定量图可读性与 `fig162` 漏标仿真。 | 闭合 |
| 第 4 波 | `L3-S06` | 补齐概念图前半部 `fig89..124` 剩余 24 张中文图 + 17 张英文图目检 | 43 文件 | 逐张核验前半部概念架构图与 `N1–N9` 符号一致性。 | 闭合 |
| 第 4 波 | `L3-S07` | 补齐概念图后半部 `fig126..154` 剩余 23 张中文图 + 17 张英文图目检 | 44 文件 | **达成全书 169/169 中文插图 100% 肉眼覆盖**，并新擒 `figures_en/fig132(a)` 英文公式粘连碰撞。 | 闭合 |
| 第 4 波 | `L3-S08` | `reports/` 13 份基准单元格、参考书目与双语审读台账深度对账 | 13 报告 | 验证 `reference_titles.json`、`benchmark_sources.json` 与正文引用闭环。 | 闭合 |
| 第 4 波 | `L3-S09` | 两卷千页 PDF 页面栅格化视觉抽检（封面/目录/窄表/公式页） | 2 PDF + 脚本 | **捕获 P1-20**：发现 PDF p.2 总目录无页码、中文 PDF p.33 窄表 `"第 13\n章"` 孤字折行。 | 闭合 |
| 第 4 波 | `L3-S10` | 121 段音频（`codes/chapters/ch*/audio` 112 + `assets/audio/real_voice` 9）SHA-256 清单与 `1,131` 条证据锁分布映射 | 140 音频/清单 + 3 台账 | 证明 `00_math` 与 `00_overview` 均为 **0 条证据锁**，可零摩擦原地扩写。 | 闭合 |
| **第 5 波**<br>独立红队 Round 4（跨槽位对抗证伪 + 英文图 338/338 封口）<br>*(10/10 满并发)* | `RT-S01` | 跨槽红队审 `Ch07/10/11/12` 依赖倒置与解耦副作用 | 8 章 | 证实 `Ch11` 对 `Ch10` 近乎零依赖、`Ch12` 对 `Ch10` 0 引用；**新擒 P1-06**（`Ch10 §10.5.1` 正文与 `E10-15` 参数混接）并修正“Ch10 零引导”夸大表述。 | 闭合 |
| 第 5 波 | `RT-S02` | 跨槽红队审 `Ch00/01/02` + 入口过时承诺全仓猎杀 | 12 文件 | 精确测定 `00_math` 纯独立散文仅 **44 行**（8 题非 16 题）、纠正 `Ch01:196` 主语缺失方向为中文漏主语，新捕获 5 处过时第0章承诺，论证原地扩写优于拆 `00a/00b`。 | 闭合 |
| 第 5 波 | `RT-S03` | 跨槽红队审 `Ch03–06` 技术密度、比特率算术与拆章切点 | 8 章 | 抽查 `Ch03` 全部核心比特率算术 100% 精确；确认 `Ch03 §3.3.2` 6 行 16 模型、`Ch04:539` 唯一漏 `\tag`，校准 `Ch06:37-39` 已有 30 秒热身反例。 | 闭合 |
| 第 5 波 | `RT-S04` | 跨槽红队审 `Ch13–19` 与 `Ch14` 前移压力测试 | 14 章 | **推翻“整章前移 Ch14”危险方案**，证明仅应抽 1 页速查卡入 `Ch01`；证实 `Ch15–17` 正文多行公式 100% 已编号、99 对双语习题零算术错。 | 闭合 |
| 第 5 波 | `RT-S05` | 跨槽红队审附录 `Ch20–22`、`HB-00..07` 及 3 项微盲区 | 24 文件 | **证伪 `Ch09 E09-01..08` 标题错位假设**；闭合 `21_appendix-guide.md:192` `<ol=2>` 与 `E21-07` 算术；清点 `ch00/research` 12 文件/21 处硬编码。 | 闭合 |
| 第 5 波 | `RT-S06` | 亲眼目检 `fig01..44` 剩余 **20 张英文 PNG** + 仿真标签权威裁决 | 21 文件 | **推翻“28/34 漏标”误报**，精确锁定 `part1` 真漏标仿真图为 **8 幅**；验证 `fig07_en/25_en` 未撞车。 | 闭合 |
| 第 5 波 | `RT-S07` | 亲眼目检 `make_quant_part2` 剩余 **39 张英文 PNG** + `AvatarForcing` 溯源 | 43 文件 | **重大红队纠偏**：证伪 `fig78/164` `Avatar Forcing` 重复点误报（实为 `2601.00664` 与 `2603.14331` 同名双论文）；新擒 `fig77_en(a)` 粘连碰撞，锁定 `part2` 16 幅漏标仿真图。 | 闭合 |
| 第 5 波 | `RT-S08` | 亲眼目检最后 **19 张英文概念图**（达成 **338/338 PNG 100% 目检**）+ 6 实验室审查 | 27 文件 | 确认 19 张英文概念图 0 中文泄漏、6 大实验室 0 CDN 离线自包含且 WebAudio 增益硬限幅安全，坐实 `lab03` 缺顶部 `implnote`。 | 闭合 |
| 第 5 波 | `RT-S09` | 跨槽实测新手首行命令与双模习题脚手架架构设计 | 40 文件 + 6 实跑 | 复现 `quickstart_demo --help` 忽略与 `first_omni_lab --pool 0/-2` 裸异常，设计零破坏 `--mode {ref,student}` 旁路填空架构。 | 闭合 |
| 第 5 波 | `RT-S10` | 5 项架构改造全链路破坏性压力测试 | 25+ 脚本/测试 | **重大惊喜发现**：`style_lint` 软阈值 **0 单测锁死**；测明物理调序/拆章会引爆 `test_publication_regressions.py:375-387` 等核心契约，测出全文检索裸索引仅 `2.33 MiB`。 | 闭合 |
| **第 6 波**<br>终轮收敛红队封口 Round 5（清零全部残余 GAP，确认 0 新 P0/P1）<br>*(10/10 满并发)* | `RT2-S01` | 全仓 87 文件过时“第0章四关卡”穷尽扫描 + `Ch00/01/02` 36 题双语验算 | 87 文件 + 3 CLI | 穷尽锁定全仓仅 12 行过时第 0 章承诺（其余 16 手册 + 17 `docs/` 0 误引）；`Ch00–02` 72 个双语题解段与 CLI 100% 数值闭合。**0 新 P0/P1**。 | 闭合 |
| 第 6 波 | `RT2-S02` | `Ch10` 英文版参数混接核实 + `Ch10/11` 36 题对账 + 方案 α/β 引用统计 | 83 文件 + 2 CLI | 确认英文版 `Ch10_en:786-824` 同源存在参数混接，`Ch11` 18 题双语 0 差异；测出方案 β 涉 `1,024+` 处引用，锁定方案 α。**0 新 P0/P1**。 | 闭合 |
| 第 6 波 | `RT2-S03` | `assets/readme/` 剩余 4 静态文件审查 + 6 实验室 Node.js 极端滑块 Fuzzing | 10 文件 + 57 用例 | `course-intro*.html` 与 `duplex-compare*.svg` 0 CDN/0 断链；6 实验室 57 组极端边界滑块动态运行 **0 `NaN/Infinity`**。**0 新 P0/P1**。 | 闭合 |
| 第 6 波 | `RT2-S04` | 5 张英文图独立二次目检定级 + 全仓 99 个单图 JSON + 2 个聚合 JSON 对账 | 106 文件 | **证伪撤回 `fig44_en` 误报**、将 `fig41_en/81_en` 校准为 P2、坐实 `fig77_en/132_en` P1；验证 99 个 `figure*.json` 8 键 Schema 100% 统一且 0 `NaN/Inf`。**0 新 P0/P1**。 | 闭合 |
| 第 6 波 | `RT2-S05` | `Ch03–Ch08` 共 108 组（216 题）双语最终答案与 6 套 CLI JSON 全量自动对账 | 18 文件 + 6 CLI | 6 套 CLI 全部 `rc=0`，216 题 3 层 `<details>` 100% 完整，**0 算术错误**（仅 `E08-02` 等轻微详略差 P2）。**0 新 P0/P1**。 | 闭合 |
| 第 6 波 | `RT2-S06` | `HB-07` `phantom_rollback` 核查 + 双卷 PDF 630 条书签树解析 + `Ch20/22` 锚点 | 11 文件 | 查明 `PhantomRollbackController` 内嵌于 `HB-07` 且实现于 `appendix_b/core`；验证中英 PDF 书签 `630 == 630` 零断链；确认 `site/20,22` HTML 已自动注入 `id="sec-*"`。**0 新 P0**。 | 闭合 |
| 第 6 波 | `RT2-S07` | `codes/` 全量 177 个 `.py`（81 个 `core/*.py` = 58 算法模块 + 23 `__init__.py`）AST 扫描 | 177 `.py` | 验证 0 全局 `random.seed`、0 外网请求、0 硬编码路径、`99.6%` 参数类型注解；登记 7 处旧章号函数名（P2）。**0 新 P0/P1**。 | 闭合 |
| 第 6 波 | `RT2-S08` | 确定性脚本生成全部 25 章 + 8 手册精确主记分卡矩阵 | 66 `.md` + 3 台账 | 输出第 3 节权威底层数据表，验证 `857 + 274 = 1,131` 条证据锁 100% 闭合零遗漏。**0 新 P0/P1**。 | 闭合 |
| 第 6 波 | `RT2-S09` | `tests/` 全量 65 个文件（64 个 `test_*.py` + `__init__.py`）硬编码契约扫描与映射 | 65 文件 | 确认 `49/64` 个 `test_*.py` 模块完全无结构硬编码，将 `15` 个契约测试精确映射到施工路线图各阶段。**0 新 P0/P1**。 | 闭合 |
| 第 6 波 | `RT2-S10` | 终审台账全部 P0/P1 路径、精确行号与逐字短引真源封口核对 | 25+ 核心文件 | 逐行核准全部 P0/P1 坐标，排除 `Ch04 (4-28)/(4-29)` 漏标误读，确认全仓收敛完成。**0 新 P0/P1**。 | 闭合 |
