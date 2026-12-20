# Phase 2 完工报告：第一公里（Ch00 原地深扩写 + Ch01 速查卡）与全站导航 / 离线全文搜索

- **阶段角色**：Phase 2 第一公里与导航 / 搜索总施工架构师（固定当前 Carbon 模型，不切分支、不 `git commit`、不重做 Phase 0 / 1A / 1B、不重打 `dist/*.pdf`）
- **仓库与分支**：`/Users/francis7999/code/github_repos/omni-language-model-tutorial` · `carbon/beginner-revision`（基线 `HEAD = aea8820`，未执行 `git commit`）
- **完工时间**：`2026-12-19T19:15:00-08:00`
- **权威依据**：`AGENTS.md`、`reports/carbon_project_review_2026-12-20.md`（§3.2 `ISS-P0-01`、`ISS-P1-02`、`ISS-P1-04`、`ISS-P1-17`；§4.2–§4.4；§5 文风宪章；§6 Phase 2 验收门禁）

---

## 一、六大强制交付项完工总览与精确计量

| 交付项 | 核心变更文件 | 最终实测指标（磁盘字节 / 摘要 / 覆盖率） | 验收状态 |
|---|---|---|---|
| **1. `Ch00` 原地双语深扩写（`ISS-P0-01`）** | `chapters/00_math-foundations.md`<br>`chapters_en/00_math-foundations.md`<br>`tests/test_edition_contracts.py` | 中文 `148,708 B`（**`145.22 KiB`**）<br>英文 `147,303 B`（**`143.85 KiB`**，双语体积比 `1.0095`）<br>`DISPLAY_COUNTS[0] = (15, 26)`，`0` TeX 差异，`0` 禁用词，`0` 英文串汉字，`style_lint --strict --fail-on-soft` 全 9 列为 `0` | **PASS** |
| **2. `Ch01` 一页双语指标与许可速查卡（`ISS-P1-02`）** | `chapters/01_problem-definition.md`<br>`chapters_en/01_problem-definition.md` | 中文 `100,000 B`（`97.66 KiB`）<br>英文 `101,237 B`（`98.86 KiB`）<br>新增 `<a name="sec-1-4-5"></a>` `### 1.4.5`，完整覆盖 **11 项核心指标**（含 `FCDR` + `TOR`/`BAR`）与 **4 层许可一票否决（`L1–L4`）+ `L01–L25` 四类陷阱原型**；`DISPLAY_COUNTS[3] = (14, 0)` 保持不变，`style_lint` 全列 `0` | **PASS** |
| **3. 双语三轨读者入口（`ISS-P1-17` / 蓝图 §4.2）** | `README.md`、`README_EN.md`<br>`scripts/course_home{,_en}/{index.html,home.css,home.js}`<br>`assets/readme/course-intro{,-en}.html` | `README.md` `30,009 B` / `README_EN.md` `30,048 B`<br>`course-intro.html` `97,947 B` / `course-intro-en.html` `96,909 B`（`0` 串汉字）<br>上线轨道一（速览选型）/ 轨道二（系统主干，显式标注 Part III `Ch09 → Ch11 → Ch10 → Ch12` 因果顺序）/ 轨道三（前沿研究 `HB-00..07`），100% 兼容 `Track A–D` 与 `export_portable.py --check` | **PASS** |
| **4. 全站顶栏一级导航与 25 章回链闭环（`ISS-P1-17`）** | `scripts/build_site.py`、`scripts/build_site_en.py`<br>`scripts/inline_layout.js`<br>`chapters{,_en}/{00,02,04,05,07,08,09,14,16,17,18,19,20,22}_*.md` | `site/` 33 活页 + `site_en/` 33 活页（另含 14+14 历史重定向页）统一注入粘性 `<header class="site-topbar">`（`HB-00..07`、`Lab 1–6`、术语表、离线搜索、语言切换；`<=920px` 零溢出）；全书 **25/25 中文 & 25/25 英文主章** 100% 具备对称且磁盘可达的 `HB` + `Lab` 回链 | **PASS** |
| **5. 真正离线静态全文搜索与防 XSS 界面（`ISS-P1-04`）** | `scripts/site_search.py`（新模块）<br>`site{,_en}/{search_index.js,site_search.js}`<br>`scripts/{quality_check.py,stage_pages.py}`<br>`.agents/skills/omni-release-and-ci/SKILL.md`<br>`scripts/README{,_EN}.md` | 中文 `site_digest = ca4726658121`（`4,398,299 B` 索引 + `32,500 B` 客户端）<br>英文 `site_digest = 8b357ae2c1b2`（`4,141,625 B` 索引 + `32,446 B` 客户端，`0` 串汉字）<br>中英严格 1:1 覆盖 **`1,355` 条记录**：`chapter_section: 686`（25 章）、`handbook_section: 174`（8 手册）、`glossary: 151`（151 双语术语）、`exercise: 338`（338 唯一习题）、`lab: 6`（6 实验室）；`<script>` 按需加载兼容 `file://` 与 `https://`，零 CDN，`\u003c` 转义 + 纯 `textContent` 防 XSS | **PASS** |
| **6. 高咬合力回归测试套件** | `tests/test_phase2_regressions.py`（新文件） | 新增 15 项正反向高咬合力回归测试方法；全仓 `unittest discover -s tests` 共 **`695` 项测试全部 `OK`**（零删改、零弱化既有测试） | **PASS** |

---

## 二、`Ch00` 与 `Ch01` 核心教学升级核验清单

1. **`Ch00 §0.1`（关卡 1A）**：
   - `§0.1.1`：4 点时域欠采样数值表亲眼抓包高频反相假音（`6500 Hz` @ `8000 Hz` $\to$ `-1500 Hz`）、零跳步折叠三角恒等式与 $f = f_s/2$ 退化边界；完整推导频域砖墙低通对应的时域 $\operatorname{sinc}$ 卷积核（正体虚数单位 $\mathrm{j}$）与 **威尔布拉汉姆–吉布斯过冲常数 $G_{\mathrm{Gibbs}} \approx 0.08949$（$\approx 8.95\%$）**，并显式区分信号处理的**吉布斯现象**与 `§0.1.4` 信息论的**吉布斯不等式**。
   - `§0.1.2`：`3-bit` 中平型均匀量化手算表、**Bennett 四假设**、均匀噪声方差 **$\sigma_e^2 = \int_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2} \frac{1}{\Delta_{\mathrm{pcm}}} e^2\,\mathrm{d}e = \frac{\Delta_{\mathrm{pcm}}^2}{12}$ 三步定积分零跳步推导**、满幅正弦功率 $A_{\max}^2/2$ 与 `6.0206 B + 1.7609 dB`、语音波峰因数（`12–18 dB`）动态余量账、严格按十进制 `kbps` 与二进制 `1,048,576 B/MiB` 核算的 `MiB/hr` 存储对比表（如 `24 kHz 16-bit mono = 384.0 kbps = 164.79 MiB/hr`）以及分贝詹森平均陷阱（`0 dB` 与 `20 dB` 功率均值 `17.03 dB` vs 错算 `10.00 dB`）。
   - `§0.1.3–§0.1.4`：`float16`（`ln(max) ≈ 11.0899`）、`bfloat16`（`≈ 88.7189`）与 `float32`（`≈ 88.7228`）指数溢出阈值及 `152k` 大词表 `float32` 累加铁律；利用 $u=1$ 切线 $\ln u \le u - 1$ 完整证明 **吉布斯不等式 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) \ge 0$**，保留 `锚点手算 0-1`，并通过三类声学 token 分布手算对比前向 KL（SFT 质量覆盖 `0.0423` vs `1.3693`）与反向 KL（第 10 章 GRPO/DiffRO 寻峰锁定）。
2. **`Ch00 §0.2`（关卡 1B）与新增 `§0.2.6`**：
   - `§0.2.1–§0.2.2`：旋转相量正交尺直觉、4 点 DFT 矩阵逐元素手算（幅度平移不变、相位旋转 $-\pi/2$、实信号共轭对称）、Gabor 时频不确定性与周期 Hann 窗 **50% 重叠 NOLA（$W_2[n] \in [0.5, 1.0]$）对比 75% 重叠常数 COLA（$W_2[n] = 1.5$）** 完整三角恒等式证明（含 `periodic=True` vs 对称窗漂移排雷）；`2×5` 梅尔投影矩阵手算与相位抹除 + 零空间折叠双重不可逆反例。
   - `§0.2.3`：因果左填充 $p_l^{\mathrm{left}} = (k_l-1)d_l$ 与感受野递推式 `(0-10)`、3 层空洞卷积栈对称 `same` 填充 `+7` 样本未来泄漏审计、`wav2vec 2.0` 7 层 `400` 点（`25.0 ms`）热身推演，以及 **生产级 Mimi `24 kHz` SEANet 10+1 层 7 列完整账本**（注意力前第 10 层 `S_10 = 960` @ `25.0 Hz`、纯卷积感受野 **`4,280` 采样点 = `178.33 ms`**；注意力后第 11 层总步长 **`1,920` @ `12.5 Hz`**、帧缓冲算法延迟 **`80.0 ms`**，彻底廓清历史感受野 $\ne$ 流式等待延迟）。
   - `§0.2.4–§0.2.5`：与 `E00-08` 参数完全隔离的不对称 $2\times 2$ 因果注意力五步手算（量化先 Softmax 后掩码的归一化破坏错误）、$t=1\to 2\to 3$ 增量 KV Cache 复用表、**32 层 1 小时会话 MHA / GQA-4 / MQA 二进制 `KiB / MiB / GiB` 显存与带宽账本**（`87.89 GiB → 5.49 GiB` 精确 `16×` 压缩，含 `repeat_interleave` vs `tile` 排障提醒）；1D RoPE 正交旋转相对距离推导、`锚点手算 0-2` 与多平面非单调余弦衰减读图提示。
   - **新增 `§0.2.6`（`#sec-0-2-6`，式 `0-13`～`0-15`）**：回合制自回归音频生成 MDP 形式化、3 行对数导数（REINFORCE）推导与常数基线 `40,402×` 降方差校验、离策略重要性采样 $\rho_t = \pi_\theta / \pi_{\mathrm{old}}$ 三动作手算（`0.30 / 0.02 = 15.0×` 爆炸与 $\varepsilon_{\mathrm{clip}}=0.20$ 对称裁剪至 `1.20×`、200 步连乘 $1.05^{200} \approx 17,292.58$ 几何平均比率预告）、以及无需 Critic 的 **GRPO 组内相对优势（总体标准差 `ddof=0` 4 轨迹手算 vs `ddof=1` 偏差对照与全对/全错零方差边界）**。
3. **`Ch01 §1.4.5`（一页双语指标与许可速查卡）**：
   - 完整对齐 `WER`（区分常规基准 `2–4 pp` 与单侧失配 `10–25+ pp` / `E14-02`）、`CER/MER`、`RTF(RTF_hop)/RTFx`、`PESQ(PESQ-WB)`（区分 P.862.2 MOS-LQO `1.02–4.64` 与原始 P.862 `-0.5–4.5`）、`STOI/ESTOI`、`MOS/CMOS`、`UTMOS`、`SIM-o`、`SIM-r`、`FAD/FAD_∞` 与 **`FCDR`（因子化对话动力学奖励，配对 `TOR`/`BAR`）**；以及 `L1–L4` 四层最弱链一票否决（式 `14-9`）与 `L01–L25` 四大商业化陷阱原型（含 `LTX-2 < USD 10M` / `LFM2-Audio <= USD 10M` 与 `Gemma 4` `E2B/E4B/12B Unified` 原生音频边界）。

---

## 三、20 路子代理执行台账（Wave 1 `10/10` 施工 + Wave 2 `10/10` 独立只读红队审计）

### 3.1 Wave 1：10/10 并行施工子代理完工记录

| 槽位 | 子代理会话 ID | 负责分片 | 状态 |
|---|---|---|---|
| `W1-S01` | `c_166a8af83ca3e35e` | `Ch00` 导言 + `§0.1.1–§0.1.4` 双语深扩写 | **COMPLETED** |
| `W1-S02` | `c_e4d8aa68d2d15962` | `Ch00 §0.2.1–§0.2.3` 时频分析、梅尔不可逆与 Mimi SEANet 10+1 层账本双语扩写 | **COMPLETED** |
| `W1-S03` | `c_bedc337e9edd4254` | `Ch00 §0.2.4–§0.2.6` 注意力/GQA、1D RoPE、MDP/重要性采样与 `§0.3.1` 索引双语扩写 | **COMPLETED** |
| `W1-S04` | `c_d4384234069967c9` | `Ch01 §1.4.5` 双语 11 指标与 4 层开源许可速查卡 | **COMPLETED** |
| `W1-S05` | `c_8242fe08195a9769` | `README{,_EN}.md` 与 `scripts/course_home{,_en}/` 三轨读者入口 | **COMPLETED** |
| `W1-S06` | `c_c1ebda0afa54a062` | 13 篇主章双语 `HB` + `Lab` 回链补齐（达成 25/25 全覆盖对称） | **COMPLETED** |
| `W1-S07` | `c_4449b77886b67f69` | `build_site{,_en}.py` 与 `inline_layout.js` 全站 33+33 页粘性顶栏与移动端响应式导航 | **COMPLETED** |
| `W1-S08` | `c_85c0f36c312fccc6` | `scripts/site_search.py` 确定性离线索引构建器、`\u003c` 安全序列化与摘要校验器 | **COMPLETED** |
| `W1-S09` | `c_9c92b66c9b47b98d` | 纯 DOM 离线搜索模态框 `site_search.js`（`file://` & `https://` 兼容）与 `quality_check.py` 门禁接入 | **COMPLETED** |
| `W1-S10` | `c_06addc9f60654ac9` | `tests/test_phase2_regressions.py` 回归套件与 `.agents/skills/omni-release-and-ci/SKILL.md` / `scripts/README{,_EN}.md` 同步 | **COMPLETED** |

### 3.2 Wave 2：10/10 独立只读红队审计发现与闭环返工记录（最终 `0 P0 / 0 P1`）

| 红队编号 | 独立审计会话 ID | 审计域 | 红队检出问题（原始分级） | 宿主闭环修复动作与复核结果 |
|---|---|---|---|---|
| `RT-01` | `c_5bb126c63cc840e6` | `Ch00 §0.0–0.1.4` 数学与双语对齐 | **`1 P0`**：`§0.1.2` `MiB/hr` 存储列混用 `1000/1024`（如 `384 kbps` 写成 `168.75` 而非 `164.79`）；**`2 P1`**：`§0.1.4` GRPO/DiffRO 误指第 15 章（应为第 10 章）、`§0.1.1`/`§0.1.4` 正文内缺显式双吉布斯概念互辨提示；**`2 P2`**：`§0.1.1` 式中斜体 `j`、`BF16` `ln(max)` 精度 `88.7189` | **全部修复并锁定**：中英 `MiB/hr` 全部更正为精确二进制值（`27.47 / 109.86 / 164.79 / 605.62 / 494.38 / ≈0.47 / ≈0.08`）并写入回归断言；第 15 章更正为第 10 章；`§0.1.1` 与 `§0.1.4` 双向增补吉布斯现象 vs 吉布斯不等式辨析；斜体 `j` 统一改为 `\mathrm{j}`（保持 `0` TeX 差异）；`BF16` 更正为 `88.7189`。**现 `0 P0 / 0 P1 / 0 P2`** |
| `RT-02` | `c_92944e76117a6351` | `Ch00 §0.2.1–0.2.3` DFT/COLA/Mel/SEANet | **`0 P0, 0 P1`**；**`2 P2`**：中文 `:536` 短窗漏标 `$H=40$` 与 `400.0 Hz`、`:659` 小标题末尾多一个右括号 `）` | **全部修复**：补齐 `$H=40$` 与 `400.0 Hz` 中英对等描述，移除 `:659` 多余右括号。**现 `0 P0 / 0 P1 / 0 P2`** |
| `RT-03` | `c_f8024b6fb237ac58` | `Ch00 §0.2.4–0.3` 注意力/GQA/RoPE/MDP | **`0 P0, 0 P1, 0 P2`**（Python 独立复算全部 $2\times 2$ 注意力、GQA `GiB`、RoPE 波长与 `ddof=0` 优势均逐位吻合） | 无需返工（**`0 P0 / 0 P1`**） |
| `RT-04` | `c_1206f4d9a578601f` | 文风宪章、`style_lint`、TeX 对等、表格列宽 | **`0 P0, 0 P1, 0 P2`**（全 8 份核心 Markdown 硬/软指标全 `0`，最大表宽 `7` 列，`0` 禁用词） | 返工后二次复跑 `style_lint --strict --fail-on-soft` 仍全列为 **`0`** |
| `RT-05` | `c_d152ca91e4b00e90` | `Ch01 §1.4.5` 11 指标与 4 层许可溯源 | **`0 P0, 1 P1`**：`PESQ-WB` 量程 `-0.5 至 4.64` 混拼原始 P.862 下界与 P.862.2 MOS-LQO 上界；**`P2`**：细化 `WER` `2–4 pp` vs `10–25+ pp`（`E14-02`）及 `LTX-2 < USD 10M` / `LFM2-Audio <= USD 10M` / `Gemma 4` 原生音频尺寸说明 | **全部修复**：明确标注 `MOS-LQO 1.02–4.64；原始 -0.5–4.5`，细化 `WER` 与许可门槛并改用 `USD` 消除同行多 `$` 伪公式风险。**现 `0 P0 / 0 P1`** |
| `RT-06B` | `c_1ab27d493587e7b3` | 25 章回链对称性与 `1,131` 条证据锁（接替阻塞态 `c_d343d2bbbf941e47`） | **`0 P0, 0 P1, 0 P2`**（`25/25` 中英主章回链 100% 对称可达，`863+176+92 = 1,131` 证据锁 `errors=0`） | 返工后复跑 `relocate_evidence_lines.py --check`：`unchanged=1131, errors=0` |
| `RT-07` | `c_9994955c5ff348c8` | 三轨读者入口与门户锚点兼容性 | **`0 P0, 0 P1`**；**`1 P2`**：`scripts/course_home{,_en}/home.js` 的 `sharedAnchors` 集合显式加入 `'course-three-tracks'` | **已修复**并重导出 `assets/readme/course-intro{,-en}.html`（`--check` 通过） |
| `RT-08` | `c_2f508c362253bd5a` | 全站 33+33 页顶栏 DOM、路径与窄屏防溢出 | **`0 P0, 0 P1`**；**`3 P2`**：窄屏两行顶栏锚点 `scroll-margin-top` 增至 `112px`、桌面端 `labs` 下拉右对齐防贴边、下拉项标题去除重复 `HB-0X` / `Lab X` 前缀 | **全部修复**并重建 `site/` 与 `site_en/`，66 页顶栏链接零断链、英文顶栏零汉字 |
| `RT-09` | `c_739a3c68b1def49c` | 离线全文搜索覆盖率、排序与 XSS 渗透测试 | **`0 P0, 0 P1`**（`14/14` 恶意协议阻断、`0` XSS sink、`file://` 可用）；**`2 P2`**：剥离英文页 `.lang-pill`（`简体中文`）使 `site_en/search_index.js` 也达 `0` CJK；同章习题卡片按 `ex.code` 去重为精确 `338` 道唯一习题 | **全部修复**：`site_en/search_index.js` 与 `site_en/site_search.js` 均达成 **`0` CJK**（并在校验器强制拦截），中英索引条目严格 1:1 对齐（`1,355` 条，`exercise = 338`） |
| `RT-10` | `c_8bc25a6d371f7f35` | 回归测试变异咬合力与操作边界审计 | **`0 P0, 3 P1, 2 P2`**：`test_phase2_regressions.py` 中 `min_bytes` 提至 `135_000`、显式断言 `\tag{0-1}..\tag{0-15}` 单调完整、扫描 `site_en/index.html` 全页非切换器可见文本零 CJK、独立词边界匹配 `MOS`、解析真实本地 Markdown 回链并校验目标文件存在 | **全部加固入库**：`test_phase2_regressions.py` 全部通过，全仓 `695` 项单元测试 `OK` |

---

## 四、全量门禁、单元测试与操作边界最终核验结果

1. **核心非 PDF 门禁全绿通过**：
   - `scripts/chapter_anchors.py --check`：**PASS**
   - `scripts/language_bars.py --check`：**PASS**（`84 documents verified`）
   - `scripts/relocate_evidence_lines.py --check`：**PASS**（`status=ok relocated=0 unchanged=1131 errors=0`：`paper=863, catalog=176, claim=92`）
   - `scripts/style_lint.py --strict --fail-on-soft`（`Ch00` 中英、`Ch01` 中英、`README` 中英）：**PASS**（`HARD=0` 且全部 8 项软指标均为 `0`）
   - `scripts/course_home{,_en}/export_portable.py --check`：**PASS**（`97,947 B` / `96,909 B, 0 stray CJK`）
   - `scripts/build_site.py` & `scripts/build_site_en.py`：**PASS**（`site` `digest=ca4726658121`；`site_en` `digest=8b357ae2c1b2`）
   - `scripts/stage_pages.py --check`：**PASS**（`Verified 14,415 local links`）
   - `scripts/bilingual_triage.py`：**PASS**
   - `scripts/review_evidence.py --check`：**PASS**（`offline_consistency: ok`）
   - `scripts/check_exercise_catalog.py --run`：**PASS**（`338 textbook IDs, 338 CLI keys, 547 equations, 676 trace callbacks`）
   - `scripts/sync_glossary.py --check`：**PASS**（`151 ZH, 151 EN (0 CJK), Ch20 §20.3 105-row parity aligned`）
   - `scripts/review_exercises.py --verify` & `--transfer`：**PASS**（`342 rows, 338 CLI keys, 751 field checks, failures=[]`）
   - `node assets/readme/lab/export-labs.mjs --check`：**PASS**（全部 6 个实验室 `0 CDN, 0 autoplay, 0 EN CJK leaks`）
   - `codes.chapters.ch00.examples.generate_ch00_audio --check`：**PASS**（`4 WAV files, 256,176 bytes, checked=true`）
   - `python3 -m unittest discover -s tests`：**PASS（`Ran 695 tests in 65.280s — OK`）**
2. **总门禁 `quality_check.py` / `quality_check_en.py` 与 Phase 5 交接说明**：
   - 运行 `scripts/quality_check.py` 与 `scripts/quality_check_en.py`，除严格遵循本阶段禁令**未重打 `dist/omni-lm-tutorial.pdf` 与 `dist/omni-lm-tutorial-en.pdf`** 所致的唯一预期项 `PDF provenance metadata check failed: PDF input source digest is stale`（留待 Phase 5 全书定稿后一次性重打双语合订本 PDF）外，其余全部网页摘要、离线搜索索引摘要、双语对齐、音频、配图、链接与文风检查 **100% 通过**。
3. **硬性操作边界核验**：
   - 当前分支：`carbon/beginner-revision`，基线 `HEAD = aea8820`（**未执行 `git commit`**，未切换分支）。
   - 保护路径检查：`git status --short -- dist/ tmp/ reports/carbon_revision_progress.md` 输出为空（`dist/*.pdf`、`tmp/`、`reports/carbon_revision_progress.md` 零触碰）。

---

## 五、监工独立验收附注（宿主环境，2026-12-20 11:05–11:14 CST）

> 本节由总负责人追加。Carbon 报告中的自报数据不直接当作验收结论；以下为宿主独立复跑、清理与纠偏记录。

- **范围与工作树**：施工前 `HEAD=aea8820`；Carbon 完成后未提交、未切分支。监工统计 **125 项**：118 个跟踪文件修改 + 7 个未跟踪新文件（`reports/carbon_revision_phase2_report.md`、`scripts/site_search.py`、`tests/test_phase2_regressions.py`、`site/search_index.js`、`site/site_search.js`、`site_en/search_index.js`、`site_en/site_search.js`）。`dist/`、`tmp/`、监工台账、真实图片文件等无非法差异；临时 `_pages/` 已由 Carbon 清理，不纳入提交。
- **监工清理**：Carbon 收尾报告后，`git diff --check` 仍指出 Ch00 中英文共 **4 行**引用块空行带尾随空格（`> `）。监工仅去掉这 4 个尾随空格，无语义/行数/引文文字变更；随后由权威构建器重跑 `build_site.py`、`build_site_en.py`（均 rc=0）。因此本报告的旧站点摘要 `ca4726658121 / 8b357ae2c1b2` 应更新为监工最终树 **`site=e2c0b96daedc`、`site_en=ebd6f3483815`**；重生成后的 `site/search_index.js` 4,398,299 B、`site/site_search.js` 32,500 B、`site_en/search_index.js` 4,141,625 B、`site_en/site_search.js` 32,446 B 与报告体量一致。清理后 `git diff --check` **rc=0**，并再次通过 Phase 1B 图面严格审计（14 个受影响/抽查项 0 错 0 警）与 Phase 2 专项测试。
- **独立专项与全量单测**：Carbon 中间态曾出现 Phase 2 专项 13 failures+2 errors；其修正后监工于最新返工树独立复跑 `tests.test_phase2_regressions` **15/15 OK**（约 5.8–10.6 s，rc=0），并在最终清理/重建后再跑仍 **15 tests OK**。监工宿主独立全量 `unittest discover -s tests`：**`Ran 695 tests in 74.037s — OK`，rc=0**（早先返工前同口径 695 全过；最终树专项与重建后再验通过）。全量 CI 日志内 Unit Tests 步骤亦为 `OK (112.89s)`。
- **内容与证据独立核验**：Ch00 中文 148,708 B / 英文 147,303 B（约 145.22/143.85 KiB，目标 135–155 KB 内）；Ch01 中文 100,000 B / 英文 101,237 B；README 30,009/30,048 B；四个最终源码体量均可复验。`relocate_evidence_lines.py --check`：**1,131 unchanged、errors=0**。双语 `course_home*/export_portable.py --check` 均 rc=0（97,947 / 96,909 B，英文零 stray CJK）。Carbon 自报 Wave1 10/10 施工、Wave2 10/10 红队（其中 RT-06 初代理阻塞后由 RT-06B 接替并完成），发现 1 P0（MiB/hr 混用 1000/1024）与多项 P1（章引用错误、PESQ-WB 量程/许可边界、测试咬合力、搜索英文 CJK 等）并逐项修复；监工独立测试与字节/证据核验支持其已闭环，但不代替逐条人工逐字学术同行评审。
- **全量门禁真实退出码（不记假绿）**：监工在宿主执行 `run_portable_ci.py` 完整运行至出版阶段，**rc=1**，Unit Tests 通过，止于 `Publication Quality Gate (ZH)`；清理重建后分别独立复跑 `quality_check.py` 与 `quality_check_en.py`，均只有唯一失败 `PDF input source digest is stale`（旧历史 PDF 对已改源/网站/搜索/章节的摘要过期）。其余非 PDF 门禁（最终站点/搜索摘要等）通过。因此 Phase 2 为**条件验收检查点**，不是全仓发布封版；最终封版仍须 Phase 5 重印双语 PDF 并复跑全量 CI 至 rc=0。
- **验收结论**：Phase 2 六项交付（Ch00 深扩写、Ch01 一页指标/许可速查卡、README/首页三轨、33+33 页顶栏 HB‑00..07/Lab1–6 与 25 章回链、离线全文搜索及安全/摘要、回归测试与文档技能同步）达到阶段验收条件，监工据此提交 Phase 2 条件验收检查点。Phase 3–5 尚未实施；本附注不将阶段通过表述为全项目完成。
