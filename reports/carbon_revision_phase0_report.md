# Phase 0 施工与两轮 10/10 子代理对抗收敛报告（门禁解锁与基础设施）

- **施工阶段**：Phase 0（门禁解锁与基础设施 / Gate Unlock & Infrastructure）
- **仓库与分支**：`omni-language-model-tutorial` · 分支 `carbon/beginner-revision`（基线提交 `d853eaf`，父提交 `b2e6790`，主干基点 `f02cb94`）
- **完工时间**：2026-12-19（America/Los_Angeles）
- **收敛结论**：已完成 **Wave 1（10/10 并发实现子代理）+ Wave 2（10/10 独立跨槽对抗审查子代理）+ 主架构师二轮集中返工与全量门禁复验**，达到 **`0 P0 / 0 P1` 完全收敛**。

## 1. 范围红线核验（零越界证明）

Phase 0 严格遵守施工红线，经 `git status -sb` 与全量发布门禁逐项复核：

1. **零改动正文与研究手册**：`chapters/*.md`（25 篇）、`chapters_en/*.md`（25 篇）、`codes/chapters/ch00/research/*.md`（8 篇）、`codes/chapters/ch00/research_en/*.md`（8 篇）全部保持原字节未动。
2. **零改动双语插图与构建产物**：`figures/*.png`（169 张）、`figures_en/*.png`（169 张）、`site/`、`site_en/`、`dist/*.pdf` 全部零字节改动；`quality_check.py`、`quality_check_en.py` 与 `portable_figure_report_checks.py`（`2,927` 项 SHA-256 摘要）100% 通过。
3. **零改动单源清单与监工台账**：`scripts/book_manifest.json`（计入站点与 PDF `SourceDigest`）、`scripts/publication_inputs.py`、`reports/carbon_revision_progress.md`、`tmp/` 均零触碰。
4. **零删减既有测试与零历史改写**：原有全部测试完整保留并在其上新增 Phase 0 专项测试套件，全仓 `66` 个测试套件共 `664` 项单元测试（`0` 失败、`0` 错误、`1` 跳过）；未执行任何 `git commit`、分支切换或历史重写。

## 2. 四大工作包交付清单与核心技术设计

### 2.1 工作包 WP-1：`scripts/style_lint.py` 与 `scripts/run_portable_ci.py` 硬阻断与软遥测解耦

1. **硬门禁与防倾倒硬上限（`--strict` 与默认 CI 始终阻断）**：
   - 完整保留原有事实、安全与排版硬规则：单章 `> 250 KB` 膨胀上限、TeX 公式内混入中文标点、`book_manifest.json` 登记的 `21` 项禁用 `arXiv` ID 与 `6` 项退役简称、正文泄漏 `40` 位原始 Git SHA、`#sec-u-*` 非法锚点、裸 Python 矩阵字面量、Layer-3 测试套件名泄漏、未完成占位符、旧版“21 篇主文档”过时表述，以及附录 A `N1 / N5 / N6 / N7 / N8` 记号冲突检查。
   - 新增三项防倾倒硬上限（拦截极端失控倾倒，同时绝不卡死耐心教学解释）：
     - `extreme_para_bloat`：中文单段 `> 1,200` 字符（`HARD_PROSE_CHAR_LIMIT = 1200`）或英文单段 `> 360` 词（`HARD_EN_PROSE_WORD_LIMIT = 360`）；
     - `extreme_paren_bloat`：单处中英文括号内文本 `> 360` 字符（`HARD_PAREN_CHAR_LIMIT = 360`）；
     - `citation_dump_wall`：正文单段（不含 `## 参考文献` / `## References`）堆砌 `>= 8` 个唯一 `arXiv` ID（`HARD_CITATION_WALL_ARXIV = 8`）或在 `> 300` 字符段落内密集罗列 `>= 7` 个年份（`HARD_CITATION_WALL_YEARS = 7`）。
2. **基于全仓实测分布标定的软文风遥测（`--strict` 默认仅输出遥测汇总，不阻断退出码）**：
   - 实测基线：全仓 `39` 份中文目标共 `4,161` 个正文段（`p50 = 161`、`p90 = 283`、`p99 = 340`、`max = 350` 字）与 `12,150` 处全角括号（`p99 = 55`、`max = 60` 字）；`39` 份英文目标共 `3,970` 个正文段（`p50 = 34`、`p90 = 61`、`p99 = 82`、`max = 99` 词，单句段 `max = 75` 词）。
   - 标定阈值（面向后续章节耐心展开初学者直觉与桥梁解释）：
     - 中文段落软告警 `PROSE_CHAR_LIMIT = 580`（建议舒适区间 `200～520` 字）；
     - 英文多句段软告警 `EN_PROSE_WORD_LIMIT = 175`（建议舒适区间 `60～155` 词），英文单句段软告警 `EN_SINGLE_SENTENCE_WORD_LIMIT = 110`；
     - 中英文括号软告警 `PAREN_CHAR_LIMIT = 120`（自动剥离行内代码、TeX 公式与带平衡括号的 Markdown 链接 URL）；
     - 中度综述墙软告警 `SURVEY_WALL_MIN_ARXIV = 5` 或 `> 300` 字符内 `SURVEY_WALL_MIN_YEARS = 4`；
     - 保留嵌套括号 `nested_paren`、跳步速通词 `speedrun`、惊悚祈使词 `alarmist`、口语俚语 `slang` 作为软遥测列。
   - 灵活门禁开关：`style_lint.py` 支持 `--fail-on-soft`、`--max-soft-warnings N`、`--max-zh-chars`、`--max-en-words`、`--max-en-single-sentence-words`、`--max-paren-chars` 及 `LintThresholds` 数据类 / `manifest["style_lint"]` 覆写；`scripts/run_portable_ci.py` 默认记录软遥测，传入 `--fail-on-soft-style` 时切换为零软告警严格阻断模式。
   - 隔离运行兼容：当精简环境中未安装第三方 `markdown` 包（如 `python -B -I` 暂存包隔离测试）时，自动回退至标准库扫描器，保持零外部强依赖。

### 2.2 工作包 WP-2：`scripts/relocate_evidence_lines.py` 加密内容锚定证据行号重定位器

针对后续章节与 `HB-06` 在前部插入初学者导读段落会导致行号整体下移、人工手改极易出错的痛点，新建 `scripts/relocate_evidence_lines.py` 并接入 `run_portable_ci.py`：

1. **三本台账共 `1,131` 条证据全覆盖**：
   - `reports/paper_readings.tsv`（`863` 行单行与多行跨度）：利用 `reading_sha256`（绑定前 9 列元数据与 `[zh_span, en_span]` 精确原文）在目标双语文档中滑动等长窗口定位唯一匹配跨度，并校验 `arXiv` 基础号或已登记论文标题锚点。
   - `reports/catalog_readings.tsv`（`HB-06` 中 `D01–D88` 与 `B01–B88` 共 `176` 行）：校验完整 `176` 个标准编号集合及 `HB-06` 路径约束，按 `| **{id}** |` 锚点候选集结合 `reading_sha256` 精确重定位双语行号（兼容 `D03 / D20 / D28 / D29 / B48` 的简称扩展列格式）。
   - `reports/claim_readings.json`（Schema 2 共 `92` 条命题）：复刻 `review_evidence.py:body_lines()` 正文区间规则（剥离围栏代码块与 `## 参考文献` / `## References` 之后内容），同时验证 `text_sha256.{zh,en}`、`reading_sha256` 与 `same_line` 有序/无序词元；若条目持久化了 `locations`（列表或 `{zh, en}` 字典格式）则同步重定位行号。
2. **零猜测安全失败（Fail-Closed）与全或无原子写回**：
   - 遇到 `0` 处匹配（原文哪怕改动 1 个数字或标点、引文被删或移入参考文献/代码块）或 `>= 2` 处重复候选歧义、UTF-8 BOM、裸 `\r`、非法 64 位十六进制摘要、损坏的 `reference_titles.json`、符号链接越界或非法 `--backup-suffix`，一律拒绝猜测并以退出码 `1`（参数错误为 `2`）安全失败，保持磁盘台账零字节改动。
   - `--apply` 采用跨台账全或无事务：全部规划通过后先经同目录临时文件 + `os.fchmod` 保持原文件 POSIX 权限（如 `0o644`）+ `fsync` + `os.replace` + 父目录 `fsync` 原子替换，任一步骤遇到异常自动回滚已写台账与备份文件，始终强制写出 LF（`\n`）换行。

### 2.3 工作包 WP-3：`scripts/audit_figure_layout.py` 双语插图几何与排版审计器升级

1. **容器收集与曲面弦宽溢出检测**：
   - 修复 `_collect_container_patches` 在定量图与概念图中对 `Circle` 容器的纳入逻辑，将无边框过滤收窄至普通背景 `Rectangle`，保留无边框填充 `FancyBboxPatch / Circle / Ellipse` 节点，同时豁免虚线参考圆环与大尺寸半透明三维背景球面（如 `fig131` 零误报）。
   - `_compute_container_overflow` 新增圆与椭圆的横向弦宽 `chord_rx` 与纵向弦宽 `chord_ry` 曲面边界计算，并对旋转椭圆（`Ellipse(angle != 0)`）通过 `patch.get_transform().inverted()` 逆变换至单位圆局部坐标系精确计算四角与四边中点的径向像素溢出。
   - 定量柱状图 `BarContainer` 新增居中柱内标签（含水平 `ha="center"` 与纵向 `rotation=90, va="center"` 柱内文字，校验 `zorder` 层级）溢出检测（如检出 `fig45` 与 `fig77` 柱内文字溢出）。
2. **同轴相邻刻度碰撞/拥挤、行内碰撞与裁切检测**：
   - 修复 Matplotlib 3.x 中刻度 `Text.axes is None` 的归属盲区，在收集阶段显式登记 `owner_ax`，仅对跨 `twinx / twiny` 兄弟坐标轴的重合刻度去重，保留同轴真实碰撞。
   - 新增同轴相邻 `xtick / ytick` 碰撞（`> 0.5 px` 报 `TICK-OVERLAP:ERROR`）与拥挤（间距 `< 2.5 px` 报 `TICK-CROWDING:WARN`，传 `--strict-crowding` 升级为 `ERROR`）、同行水平文字碰撞/拥挤（`TEXT-OVERLAP` / `TEXT-CROWDING`），并修复 `-45°`（`135°`）斜置平行刻度在 `_oblique_pair_really_collides` 中的有符号法向距离计算。
   - 新增 `clip_on=True` 轴内文字/角标被坐标轴边框腰斩的 `TEXT-CLIPPED:ERROR` 检测（先合并 `bbox_patch` 计算 `visual_bbox` 再判定越界与裁切）。
3. **全方位临时目录写入隔离**：
   - 在 `_audit_language` 中同时拦截 `plt.Figure.savefig`、`Image.open`、`Image.Image.save`、`Path.write_text`、`Path.write_bytes`、`Path.read_bytes`、`io_contracts.write_json_report`、`os.chmod` 与 `os.replace`，确保运行版面审计绝对不会向 `figures/`、`figures_en/` 或 `reports/` 写入任何字节。

### 2.4 工作包 WP-4：治理规范、工作区技能与工具链双语文档同步

同步更新 `AGENTS.md`、`AGENTS_EN.md`、`scripts/README.md`、`scripts/README_EN.md`、`docs/README.md` 及 5 份关联工作区技能（`.agents/skills/omni-{chapter-evidence-sync,figure-pipeline,release-and-ci,exercises-and-kernels,upstream-and-benchmarks}/SKILL.md`），统一写入解耦后的文风软硬阈值、`relocate_evidence_lines.py` 工作流、`audit_figure_layout.py --strict-crowding` 参数以及全仓实测 **`66` 个测试套件 / `664` 项单元测试**（其中 `test_skills_and_layout_guards.py` 含 `16` 项守卫测试）。

## 3. 两轮 10/10 并发子代理编排与红队返工总账（共 20 个独立子代理会话）

### 3.1 Wave 1：10/10 并发实现与交叉契约预审波次

| 槽位 | 会话 ID | 角色定位 | 独占职责范围 | 状态 |
|---|---|---|---|---|
| `W1-S01` | `c_bcd2023413d504e6` | `Style Lint Refactoring Engineer` | `scripts/style_lint.py` 硬阻断/软遥测解耦、阈值配置与 CLI 参数实现 | 已完成并合入 |
| `W1-S02` | `c_8e484cf48ee224b7` | `Portable CI Gate Integrator` | `scripts/run_portable_ci.py` 接入 `relocate_evidence_lines.py --check` 与 `--fail-on-soft-style` | 已完成并合入 |
| `W1-S03` | `c_b2cec2a1af63f109` | `Cryptographic Evidence Relocator Architect` | `scripts/relocate_evidence_lines.py` 三台账 SHA-256 内容锚定校验与原子重定位实现 | 已完成并合入 |
| `W1-S04` | `c_bd7c597eddd6487b` | `Figure Layout Auditor Engineer` | `scripts/audit_figure_layout.py` 圆形/弦宽/柱标溢出、同轴刻度碰撞拥挤与裁切检测实现 | 已完成并合入 |
| `W1-S05` | `c_3a8d5be2bb0f2652` | `Evidence Relocator Test Engineer` | `tests/test_relocate_evidence_lines.py` 单元测试与合成/实盘偏移回归编写 | 已完成并合入 |
| `W1-S06` | `c_2e2dc3de88363fe7` | `Style Lint Test Engineer` | `tests/test_style_lint_thresholds.py` 软硬解耦、阈值覆写与反倾倒上限单测编写 | 已完成并合入 |
| `W1-S07` | `c_7ee5978ed4d95224` | `Figure Layout Test Engineer` | `tests/test_skills_and_layout_guards.py` 新增圆形容器、圆弦溢出、刻度拥挤、柱内与裁切单测 | 已完成并合入 |
| `W1-S08` | `c_3009a5b18923ae51` | `Governance & Skill Runbook Editor` | `AGENTS.md`、`AGENTS_EN.md` 与 3 份核心 `SKILL.md` 规范同步 | 已完成并合入 |
| `W1-S09` | `c_019d0c4cd45b59c6` | `Toolchain Documentation Editor` | `scripts/README.md`、`scripts/README_EN.md`、`docs/README.md` 双语工具链文档同步 | 已完成并合入 |
| `W1-S10` | `c_ec44fb6980aa5065` | `Cross-Contract & Failure-Mode Auditor` | 跨脚本公开符号兼容性、Digest 爆炸半径与失败模式预审 | 已完成并合入 |

### 3.2 Wave 2：10/10 独立跨槽对抗红队审查与返工闭环

| 槽位 | 会话 ID | 角色定位 | 检出核心问题（P0/P1/P2） | 二轮返工闭环动作 |
|---|---|---|---|---|
| `W2-R01` | `c_4b8f48e5a2513434` | `Style Lint Parser Red-Teamer` | 含内嵌括号 URL（如 Wikipedia 链接）被正则截断导致 SHA 误报与长括号漏剥离；`N1–N7` 及全角括号未先屏蔽行内反引号代码；英文常见缩写断句与 Setext/缩进代码块识别 | 在 `style_lint.py` 实现平衡括号链接扫描器 `_replace_markdown_links`、行内代码先行掩码（保留 `N7` 显存反引号规则）、扩展缩写表与代码块过滤（`RW-01..03`） |
| `W2-R02` | `c_cfbfcf5fd8a3f867` | `CI and CLI Gate Red-Teamer` | `LintThresholds` 未拦截 `bool`/`<=0`/`soft > hard` 倒挂配置；CLI 传入不存在路径或负数 `--max-soft-warnings` 抛未捕获异常 | 新增 `LintThresholds.__post_init__` 严格不变量校验与 CLI 退出码 `2` 干净报错（`RW-04`），并补齐单测 |
| `W2-R03` | `c_da956467208ba9eb` | `Paper Readings Relocator Red-Teamer` | 大规模重复行会导致歧义预览字符串膨胀；`reading_sha256` 未校验 64 位小写十六进制格式 | 增加 `SHA256_HEX_RE` 格式校验与 `MAX_AMBIGUOUS_PREVIEW = 5` 短路截断（`RW-07`） |
| `W2-R04` | `c_d587d3cb215eacc9` | `Catalog and Claim Ledger Red-Teamer` | `_plan_catalog_ledger` 需强制单行 `HB-06` 路径与完整 `176` 个 `D01..B88` 集合校验；`reference_titles.json` 损坏时需 fail-closed | 在 `_plan_catalog_ledger` 与 `_plan_claim_ledger` 补齐 `EXPECTED_CATALOG_IDS`、单行 `HB-06` 约束及 `reference_titles.json` 严格校验（`RW-06`） |
| `W2-R05` | `c_79829d34bb7d3ec5` | `Filesystem Atomicity Red-Teamer` | **P0**：`NamedTemporaryFile` 默认 `0o600` 权限在 `os.replace` 后覆盖台账原 `0o644` 权限；需阻止符号链接逃逸 `--root` 与路径穿越 `--backup-suffix`，并补齐父目录 `fsync` | 在 `_atomic_write_bytes` 增加原文件权限读取与 `os.fchmod` + 父目录 `fsync`，新增 `_resolve_under_root` 与 `_validate_backup_suffix` 及备份异常回滚（`RW-05`），单测验证 `0o644` 保持 |
| `W2-R06` | `c_c4eae07046c834fa` | `Figure Container Geometry Red-Teamer` | 旋转 `Ellipse(angle!=0)` 轴对齐外框会漏检短轴溢出；椭圆缺少纵向弦高 `chord_ry`；纵向柱状图 `rotation=90` 柱内文字未覆盖；无边框填充 `Circle/FancyBboxPatch` 被 `ec[3]==0` 误滤 | 引入 `patch.get_transform().inverted()` 单位圆精确变换、`chord_ry`、`rotation=90` 柱内文字支持与 `zorder` 校验，收窄无边框过滤至纯 `Rectangle`（`RW-08`） |
| `W2-R07` | `c_a66a3f7bdb660df4` | `Typography and Isolation Red-Teamer` | 临时目录隔离漏挂 `Path.write_bytes` 与 `os.replace`；`twinx` 刻度去重缺少 `prev.owner_ax is not item.owner_ax`；`clip_on` 轴外剔除应在计算 `visual_bbox` 之后；`-45°` 斜置标签法向距离因 `abs(sin/cos)` 失真 | 补挂 `Path.write_bytes` 与 `os.replace`、增加跨轴判据、前置 `visual_bbox` 计算、统一 `ytick` 拥挤阈值并改用有符号 `sin/cos` 法向向量（`RW-09`） |
| `W2-R08` | `c_d4b6bf7b38af4848` | `Unit Test Anti-Circularity Auditor` | 独立 SHA-256 计算验证非循环；建议补充精确 `N` vs `N+1` 阈值边界、旋转椭圆、`ytick`、`-45°` 斜标、权限保持与字典格式 `locations` 单测 | 在三大测试文件中新增 6 组高强度边界与对抗测试，核心 4 套件增至 `49` 项测试、全仓增至 `664` 项测试（`RW-10`） |
| `W2-R09` | `c_3915f56dc60d6330` | `Governance and Bilingual Docs Auditor` | 双语 README 零残留 CJK 且通过 `--fail-on-soft`；检出 `AGENTS*.md`、`scripts/README*.md` 与 2 份 `SKILL.md` 中遗留旧单测总数 `634 / 657` 及 `15` 项守卫数 | 已将全部相关文档精确同步为 `66` 个套件 / `664` 项单测（`16` 项守卫测试），并在 `omni-upstream-and-benchmarks` 补充 `HB-06` 自动重定位说明（`RW-11`） |
| `W2-R10` | `c_5153f7e7e0cb6adf` | `Phase 0 Compliance and Scope Gatekeeper` | 核验 `publication_inputs.py`、`stage_pages.py` 显式白名单及既有脚本公开 API 符号 100% 兼容 | 确认新建脚本与报告文件完全不扰动站点/PDF `SourceDigest` 与 Pages 暂存包 |

## 4. 全量测试与门禁实测记录

1. **全量单元测试**：`66` 个 `tests/test_*.py` 套件共运行 **`664` 项测试**（`PASS = 663`、`SKIP = 1`、`FAIL = 0`、`ERROR = 0`），其中 Phase 0 核心四套件 `49/49` 全绿（`test_style_lint_thresholds.py` `10` 项、`test_relocate_evidence_lines.py` `15` 项、`test_skills_and_layout_guards.py` `16` 项、`test_toolchain_and_manifest.py` `8` 项）。
2. **证据重定位门禁**：`scripts/relocate_evidence_lines.py --check` 验证全仓 `863` 条 `paper_readings.tsv`、`176` 条 `catalog_readings.tsv`、`92` 条 `claim_readings.json`（合计 `1,131` 条）状态均为 `ok`（`0` 错误、`0` 漂移）。
3. **双语文风门禁**：
   - 中文 `39` 份目标 `--strict`：退出码 `0`（`0` 硬失败，`5` 条既有软遥测）；`scripts/README.md` 在 `--strict --fail-on-soft` 下 `0` 硬失败、`0` 软告警。
   - 英文 `39` 份目标 `--strict --en`：退出码 `0`（`0` 硬失败，`16` 条既有软遥测）；`scripts/README_EN.md` 在 `--strict --fail-on-soft --en` 下 `0` 硬失败、`0` 软告警。
4. **双语插图版面审计抽检**：`scripts/audit_figure_layout.py --lang both --only fig07,fig25,fig34,fig45,fig48,fig77,fig101,fig131,fig132` 准确检出既有图表的真实刻度重叠（`fig07/25/48`）、柱内文字水平/垂直溢出（`fig45/77`）、轴框裁切（`fig25/45`）与数值重叠（`fig34`），同时对 `fig101` 与 `fig131` 半透明三维球面保持 `0` 假阳性，且 `figures/`、`figures_en/`、`reports/` 零字节污染。
5. **全仓跨平台便携 CI 单入口**：`scripts/run_portable_ci.py` 串联锚点、84 份语言栏、双语文风、便携课程首页、6 张 README SVG、浏览器实验室契约、251 仓锁表、基准与双语分诊、插图证据、双工回放、音频清单、`review_evidence --check`、`relocate_evidence_lines --check`、342 项练习目录、`portable_figure_report_checks`（169+169 图、99 份报告、2,927 项摘要）、全部零 GPU 实验与附录核验、18 套音频 `--check`、664 项单测及中英 `quality_check{,_en}.py` 全部一次性通过。

## 5. 遗留风险与后续 Phase 1+ 衔接说明

1. **既有插图历史版面与缺字债务（按红线留待图形重绘阶段处理）**：`audit_figure_layout.py` 现已具备检出 `fig07/25/34/45/48/77/132` 等既有图表中真实 `TICK-OVERLAP`、`BOX-OVERFLOW`、`TEXT-CLIPPED` 及 macOS `Hiragino Sans GB` 缺 `U+2212` 减号字形（`FONT-WARN`）的能力；因 Phase 0 严禁改动 `figures/*.png`、`figures_en/*.png` 与 7 个制图脚本，这些既有图表问题按计划留待后续制图修订阶段逐图清零。
2. **既有正文 21 条软文风遥测基线**：当前未改动正文下中文有 `5` 条、英文有 `16` 条软文风告警作为基线遥测输出；后续各章执行初学者友好化改写时，可直接通过 `--verbose` 或 `--max-soft-warnings` 追踪单章软告警收敛，并在改写后运行 `scripts/relocate_evidence_lines.py --apply` 与 `--check` 自动同步行号。
