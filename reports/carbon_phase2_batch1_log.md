# Phase 2 · Batch 1 施工与终验报告（权威重定向路由 + 跨文件证据迁移器 + Manifest `code_pkg` 与 §5.3 解耦 + `A1` 共享渲染抽离 + 双卷正式 PDF/UA-1）

- **终稿时间**：`2026-12-21T14:48:00-08:00`
- **分支与基准提交**：唯一分支 `main`，基准 `HEAD = origin/main = 71419c26c4336bca56fe402ad60008c9158e1f8f`（父提交 `aaa9fd07d6151a44386b25eeb08cddb26afb8d85`，祖父提交 `2996be9d7783c6b91d8f0bc5caae68a6d82cb4c6`）。所有待办事项均已闭环清零，未执行任何 `git add / commit / push / branch`，未进入 Batch 2。
- **施工红线与 Batch 0 冻结边界核验**：
  - **零**章节物理挪移、拆分或重编号；**零**双语教材正文（`chapters/*.md`、`chapters_en/*.md`）、研究手册、浏览器实验室、习题文本与题号、公式、配图 PNG、99 份定量 JSON、音频 WAV、`SOURCES.lock.json` 及三份证据账本（`paper_readings.tsv`、`catalog_readings.tsv`、`claim_readings.json`）改动；
  - **零** `requirements.txt` 改动：全部生产脚本与单测 100% 仅依赖仓库锁定的 6 个零 GPU 包（`numpy`、`matplotlib`、`Markdown`、`pypdf`、`pillow`、`fonttools`）与 Python 标准库；
  - **Batch 0 冻结交付物 100% 字节未动**：`scripts/verify_phase2_conservation.py`（SHA `fd19ddcb7b36db5e37c871122a92b4a05312e5b885a4d50069d933c9ff0f3cc4`）、`reports/phase2_conservation_baseline_2996be9.json`（SHA `139a89c2e8f121a6fa9c6a6a5391cece1640d7192c8d1a1fa18cfd3007b20cb7`）、`tests/test_phase2_conservation.py`（SHA `bb16145a5604bb6d250d3b243e435e97b4bf55c22d8ee57a06b5eeb09c4b70ff`）、`tests/test_phase2_batch0_pdf_compact.py`（SHA `be9399c4a65bd3535df189ef143df3ee771a0c65797162cf08d91051471a9902`）、`reports/carbon_phase2_batch0_log.md`（SHA `576364bb3f6510372d9878cbba36016ed620e8aa034c46a7640c8ad7406786fe`）在宿主实盘核验分毫不差。

## 1. Batch 1 核心基础设施施工、`A1`/`A2` 设计闭环与红队 10 项加固

### 1.1 子项 1：权威旧路由重定向表与跨文件片段跳转基础设施（`scripts/legacy_redirects.{json,py}`）

1. **双态路由表与一跳扁平化闭包**：
   - `active_redirects` 完整承载现行 25 章布局下的 `14` 条 `v4` 历史文件名重定向；`staged_option_c` 按已批准蓝图 `reports/carbon_phase2_architecture_replan_2026-12-21.md` §⑥ 与 `chapter_mapping_2026-12-21.json` 预置 Option C 全量 `28` 条一跳直达路由，显式剔除将在 Option C 恢复为正式章名的 3 个规范文件名（`09_full-duplex-dialogue.html`、`10_voice-agent-engineering.html`、`16_safety-watermarking-privacy.html`），确保当前 25 章站点全绿且后续切章零陈旧桩残留；
   - 支持 `#sec-*` 与 `#eXX-YY` 精确跨文件片段跳转（覆盖 `10_sft` / `11_sft` 拆分为 `12_multimodal-sft` 与 `13_audio-reinforcement-learning` 后的全部小节与习题锚点），以及 `in_page_fragment_redirects`（存活正式页 `00_math-foundations.html#sec-0-2-6 -> 13_audio-reinforcement-learning.html#sec-13-1` 页内接管脚本）；
   - 严格 fail-closed 校验：拦截自环、多跳链式重定向、存活规范页冲突、跨页环路、非法 URL scheme/路径越界、HTML/JS 注入字符及 `Object.prototype` 原型链保留键。
2. **双语站点、质量门禁与离线发布包接线**：
   - 接入 `scripts/build_site.py`、`scripts/build_site_en.py`、`scripts/quality_check.py` 与 `scripts/stage_pages.py`；重编后 `site/` 新源摘要为 `a8cc62fd3719`（`49` 个文件），`site_en/` 新源摘要为 `4d011fa3ada9`（`49` 个文件），`stage_pages.py` 离线包 `14,596` 条本地链接校验全绿。

### 1.2 子项 2：跨文件证据行号迁移器与技能同步（`scripts/relocate_evidence_lines.py`）

- 扩展 `--rename-map <json>` 与 `--cross-file`，统一覆盖 `reports/paper_readings.tsv`（`863` 条）、`reports/catalog_readings.tsv`（`176` 条）与 `reports/claim_readings.json`（`92` 条，含 `text_sha256` 锁校验与迁移后安全重封签）共 `1,131` 条证据记录；对多候选歧义匹配、文本篡改、中英拆章非对称映射或冲突 arXiv 版本号一律 fail-closed 并回滚；
- 将 `scripts/relocate_evidence_lines.py` 与 `scripts/review_evidence.py` 中的附录阅读清单标题正则由硬编码 `21.2.5` 泛化为 `r"^### \d+\.2\.5 "`，同步更新 `.agents/skills/omni-chapter-evidence-sync/SKILL.md`；现库 `--check` 校验 `relocated=0, unchanged=1131, errors=0`。

### 1.3 子项 3：`book_manifest.json` `"code_pkg"`、§5.3 八处硬编码解耦与 `A1`/`A2` 闭环

1. **Manifest `"code_pkg"` 与 §5.3 动态派生重构**：
   - `scripts/book_manifest.json` 全部 25 章显式声明 `"code_pkg"`（`ch00..ch19`、`appendix_a..c` 或 `null`）；`scripts/manifest_utils.py` 新增 `validate_manifest_code_pkgs`、`chapter_by_code_pkg`、`chapter_by_number` 与 `pdf_manifest_digest_bytes`；
   - 完成蓝图 §5.3 规定的生产脚本（`scripts/sync_glossary.py`、`scripts/style_lint.py`）及 8 个测试文件（`test_build_site_and_pdf.py`、`test_phase1a_regressions.py`、`test_phase2_regressions.py`、`test_phase3_regressions.py`、`test_revision_handbooks.py`、`test_revision_publication.py`、`test_skills_and_layout_guards.py`、`test_toolchain_and_manifest.py`）解耦。
2. **`A2` 有界语义切片（零图表重绘）**：
   - `scripts/portable_figure_report_checks.py` 新增 `_book_manifest_matches_pinned_asr_slice()`，在不重绘 `fig26`/`fig67` 的前提下对 `book_manifest.json` 执行结构完整度（章节唯一性、安全路径、`code_pkg` 对应包目录存在性）与第 5 章 ASR 固定元数据切片双重校验，全仓 `169+169` 张 PNG 与 `99` 份 JSON 报告共 `2,927` 项实时 SHA-256 校验零重绘通过。
3. **`A1` PDF 来源摘要彻底窄化（抽离 `scripts/shared_content_render.py`）**：
   - 将 `build_pdf.py` 实际使用的 `13` 个共享渲染函数/正则及其 `33` 个私有支撑符号（共 `46` 个符号精确传递闭包）抽离至纯渲染模块 `scripts/shared_content_render.py`（`24,687 B`，仅依赖标准库与 `build_markdown_helpers.py`）；
   - `build_site.py` 原位重导出保持 `100%` 兼容，`build_pdf.py` 与 `build_pdf_en.py` 直接导入并哈希 `shared_content_render.py` 与 `pdf_manifest_digest_bytes`，对 `build_site{,_en}.py`、`legacy_redirects.{py,json}`、`site_search.py` 实现 **零 import、零字节哈希耦合**；
   - 抽离前后 `98` 个双语站点文件与两份 10 MB 级合订本 HTML 除 12 位摘要令牌外 **100% 字节恒等**；`tests/test_phase2_batch1_infra.py` 通过 AST 静态隔离、`7` 类纯站点磁盘改动反例（站点摘要变、双语 PDF 摘要不变）与 `11` 类共享渲染/打印资产磁盘改动正例（双语 PDF 摘要联动变化）验证闭环。

### 1.4 双轨独立红队审计 10 项加固汇总

- **Track A（重定向、Manifest 与测试套件）**：`[P1-A1]` `normalize_in_page_fragment_redirects` 拦截二级跳与跨页环路；`[P1-A2]` `test_phase1a_regressions.py` 还原 `\\sim` 字面反斜杠正则转义；`[P2-A3]` `_book_manifest_matches_pinned_asr_slice` 强制校验全章唯一性、路径越界与 `code_pkg` 真实目录；`[P2-A4]` `build_site_en.py` 复用内存 `active_redirects` 消除非默认路径越界读盘；`[P2-A5]` 锚点名拒绝 `__proto__`/`constructor` 等原型保留键。
- **Track B（跨文件证据迁移器）**：`[P1-B1]` 多候选模式下前置阻断目标文档冲突 arXiv 版本号并透传写后复检回滚详情；`[P1-B2]` 仅提供文件级映射缺 `documents` 时对 `claim` 台账显式报 schema 错误；`[P2-B3]` `catalog_readings.tsv` 未命中 `rename_map` 时与 `paper` 台账一致回退 `--cross-file`；`[P2-B4]` 写盘异常或复检回滚时自动清理新建 `.bak`；`[P2-B5]` `rename_map` 源键含首尾空白时严格阻断。

## 2. 双卷正式 PDF/UA-1 指纹与同口径留白对照表

按批准官方路线（无 `--fast`、同源 `STHeiti` / `Helvetica Neue` / `Menlo` 字体、`--build-date 2026-12-21`、仓库外 `CHROME_BIN` 包装器不改仓库门禁）正式重编双卷 PDF/UA-1，经同目录临时区逐卷核验 SHA-256、字节、PDF 头尾、`pypdf` 结构与摘要后，已在 `publication_lock` 下原子 `os.replace` 安装至宿主 `dist/`：

| 指标 | 中文卷 `dist/omni-lm-tutorial.pdf` | 英文卷 `dist/omni-lm-tutorial-en.pdf` |
|---|---|---|
| 字节数（KiB / `< 50 MiB` 门禁） | `41,400,316 B`（`40,430.0 KiB`，较 Batch 0 `+670 B`，PASS） | `40,064,869 B`（`39,125.8 KiB`，较 Batch 0 `-6 B`，PASS） |
| 文件 SHA-256 | `a615f6ed0245fc6f6782e05eb3735a60c24a66f827879756b636e2ae52e4d7ef` | `33ab3ee7dcac30bbd31396a9b2b79595b4d9bd43be02da10609fa2cea90bb4c8` |
| 总页数 / `/SourceDigest` | `1,294` 页（零页数漂移） / `ef2049bc0c7c` | `1,350` 页（零页数漂移） / `5d5aab9015a8` |
| `/HTMLInputSHA256` | `a3038b68faabba71a3e93838d702a4e2f36bbe802808ab8e1f96fbde379ce430` | `abe9e552c38615a3f0b9e25bc7e79ea5f37cba48ef626d4db961b7a583b13438` |
| `/BuildDate` & PDF/UA 根属性 | `2026-12-21`，`Marked=True`，`StructTreeRoot=True`，`Lang=zh-CN`，`XMP=True` | `2026-12-21`，`Marked=True`，`StructTreeRoot=True`，`Lang=en-US`，`XMP=True` |
| 结构化标签、书签与链接 | `/Formula=22,182`，`/ActualText=22,182`，`/LBody=4,712`，`/RoleMap=2`，`min_CTM=0.7500`，`632` 书签（`25/156/451`），`4,016` 内链 + `1,696` 外链 | `/Formula=21,336`，`/ActualText=21,336`，`/LBody=4,734`，`/RoleMap=2`，`min_CTM=0.7500`，`632` 书签（`25/156/451`），`4,022` 内链 + `1,726` 外链 |
| `fitz` 留白（监工宿主独立复核） | `>65%` 留白 `14` 页，与 Batch 0 线上版同集合、逐值无恶化 | `>65%` 留白 `8` 页 `(261, 317, 571, 620, 752, 1065, 1182, 1350)`，与 Batch 0 同集合、逐值无恶化 |
| `pypdfium2` 像素留白（云端同口径对标） | `>65%` 留白 `13` 页 `[17,35,144,249,490,548,596,788,850,960,1131,1252,1294]`，`mean 12.31% / med 9.98% / P90 19.24% / P99 60.33%`（与 Batch 0 `0.00%` 差异） | `>65%` 留白 `8` 页 `[261,317,571,620,752,1065,1182,1350]`，`mean 12.03% / med 9.98% / P90 18.53% / P99 50.12%`（与 Batch 0 `0.00%` 差异） |

## 3. 工作树范围、`git diff --shortstat` 与核心文件 SHA-256 清单

- **已跟踪变更统计（相对 `HEAD = 71419c2`）**：`120 files changed, 1572 insertions(+), 1205 deletions(-)`（含 `16` 个脚本/配置/单测/技能文件、`2` 份正式 PDF、`54` 个 `site/` 构建产物与 `48` 个 `site_en/` 构建产物）；`git diff --summary` 零权限模式漂移，`git diff --check` 零空白错误。
- **新增未跟踪文件（共 `5` 个）**：`scripts/legacy_redirects.json`、`scripts/legacy_redirects.py`、`scripts/shared_content_render.py`、`tests/test_phase2_batch1_infra.py`、`reports/carbon_phase2_batch1_log.md`（无任何临时文件残留）。

| 路径 | 状态 | 权限模式 | 字节数 | SHA-256 |
|---|---|---|---:|---|
| `scripts/book_manifest.json` | `M` | `0644` | `57,292` | `0e1ec9626cee98cf1b89aec6519e5e10b97075d85ab947319196a486ea002134` |
| `scripts/manifest_utils.py` | `M` | `0644` | `6,254` | `f7d82911040fdb4863ea60d1fa41a8ad2de58dac019e08b68b01a6b40ce3d600` |
| `scripts/legacy_redirects.json` | `??` | `0644` | `31,735` | `423c6d0908286816d1e59517b4391efd387fb4fa11e6c57a6cb5bc6d6d548e99` |
| `scripts/legacy_redirects.py` | `??` | `0644` | `27,449` | `09d529e20a59ff0a15edc7cd8bb253b5ea3f2654b2a1571ef7f1464830dc9529` |
| `scripts/shared_content_render.py` | `??` | `0644` | `24,687` | `59ae3360d277e32cdbcbc8636e7c62149f2cf0d3a420a2a4221932d3b64eb7e1` |
| `scripts/build_site.py` | `M` | `0644` | `74,928` | `2c5db0ee7efcd19f5da4a6716e89f22e7c6078ed9995a5d6a66f295b594386a5` |
| `scripts/build_site_en.py` | `M` | `0644` | `19,381` | `3ac1667040346e0932ea83121089a9c6edf26cae3b316ba3bf9d64c50a8d7ce8` |
| `scripts/build_pdf.py` | `M` | `0644` | `212,882` | `098115bb4254092afbf534a7125215d73f00864891ca8bbc1f6cba9cca028e40` |
| `scripts/build_pdf_en.py` | `M` | `0644` | `5,671` | `a00cc51bbcdc832b68489fbcc7bdecf809f6ee3708ed0a99b74d81ac9916e309` |
| `scripts/portable_figure_report_checks.py` | `M` | `0755` | `157,711` | `d84c69026b62fdf228cf29f96d7f9ca0139f36a6585d0cd0b4ef94fd925d61b6` |
| `scripts/quality_check.py` | `M` | `0644` | `50,062` | `c37690be93f8c0600b8ec909af91182de7a2a280842309044fff6846090f5ef0` |
| `scripts/relocate_evidence_lines.py` | `M` | `0644` | `80,408` | `df1750b8d0bc2955386bb5be7532a3f8254ef0ff59c15757643dda9697f94eea` |
| `scripts/review_evidence.py` | `M` | `0644` | `20,951` | `691701e8ebc5831984db4de8aa68213b246e60bdc98c79572d9b32ef7a819e7d` |
| `scripts/stage_pages.py` | `M` | `0644` | `10,897` | `d3f03a082fedfe97ea2429e5cce0c79b2434644b34c0804807b362a9fcd5ba0a` |
| `scripts/style_lint.py` | `M` | `0644` | `40,665` | `66a1622704e558f74be03fd615b10e1810dd14a682a6072809bcf4d48ae0bd40` |
| `scripts/sync_glossary.py` | `M` | `0644` | `55,860` | `5ab5a590e9e8c54f65a569662d96367f290637ee18991d79df37efc0bfe7262a` |
| `.agents/skills/omni-chapter-evidence-sync/SKILL.md` | `M` | `0644` | `10,574` | `5526e2980a80548cfbecd2f1c397da694a71599c2dd793278dd2c02a9ca71b66` |
| `tests/test_phase2_batch1_infra.py` | `??` | `0644` | `47,182` | `5d8eb6d6dc96b6b5d28d09de200f3c8a01a911feb74d519ac762bf40851f6db0` |
| `tests/test_build_site_and_pdf.py` | `M` | `0644` | `56,120` | `f5dc2ef1ec9ef85c087f4d86f0c9bf116be926b69e9f620fac213d4e24535de2` |
| `tests/test_phase1a_regressions.py` | `M` | `0644` | `22,917` | `616ee116784e9a551432d06bbc461ab5e9c28d8ac05c114c17be7c9fb4640c91` |
| `tests/test_phase2_regressions.py` | `M` | `0644` | `38,108` | `5c074985de19a4575d5eca640f420f09efb9355d08735d4e25f1d63fdb6c37a5` |
| `tests/test_phase3_regressions.py` | `M` | `0644` | `21,853` | `767a31c7c741767dcb1d8841ea52ca4243293c221c1cfb734acff73b0b466b90` |
| `tests/test_revision_handbooks.py` | `M` | `0644` | `29,216` | `446d1749853ff58a1d4fc419ec1247ed4b97aef06f976b67cd7da4a9e341a103` |
| `tests/test_revision_publication.py` | `M` | `0644` | `19,151` | `c9ebde732ca8a05483d2f5597f1b1f21444e9690b0b02d211fa44cccdcee7b62` |
| `tests/test_skills_and_layout_guards.py` | `M` | `0644` | `29,397` | `15154ff6d6638b6c584facb9aa73c77a79f687098e36e38f7027c18303c9ebf0` |
| `tests/test_toolchain_and_manifest.py` | `M` | `0644` | `6,774` | `fb9eb7402c27a1a8b573a81da41be2bce3df307aa625a3dfb934063745e7e81b` |
| `dist/omni-lm-tutorial.pdf` | `M` | `0644` | `41,400,316` | `a615f6ed0245fc6f6782e05eb3735a60c24a66f827879756b636e2ae52e4d7ef` |
| `dist/omni-lm-tutorial-en.pdf` | `M` | `0644` | `40,064,869` | `33ab3ee7dcac30bbd31396a9b2b79595b4d9bd43be02da10609fa2cea90bb4c8` |

## 4. 锁定 6 依赖门禁与全量 `787` 项单测验证记录（含宿主文件权限回归修复与环境边界）

全仓现共 `76` 个测试文件、**`787` 个测试方法**（Batch 0 基线 `776` 项 + 新增 `tests/test_phase2_batch1_infra.py` `11` 项）：

1. **宿主首次文件权限位回归 → `chmod 755` 修复 → 复验通过（如实记录）**：
   - 将云端修改后的 `scripts/portable_figure_report_checks.py` 覆写物化至宿主时，跨端文件写入通道默认创建为 `0o644`（`git diff --summary` 显示唯一的 `mode change 100755 => 100644`，文件字节与 SHA `d84c6902...` 完全未变；云端镜像内该文件始终保持 `0o755`）。
   - 该权限位丢失导致监工在宿主首次全量运行 `787` 项单测（以及 Carbon 在宿主沙箱抽跑 `test_phase1a_regressions`）时出现唯一失败：`test_phase1a_regressions.TestPhase1ACliAndLab03.test_quickstart_whole_module_provenance_fail_closed`（第 385 行断言 `mode & 0o111` 失败），首次宿主全量运行中其余 **`786` 项全部通过**。
   - 经 `chmod 755 scripts/portable_figure_report_checks.py` 恢复原仓库 `100755` 模式位后，`git diff --summary` 模式差异彻底消失，宿主现树所有跟踪文件模式位与 `HEAD` 100% 一致：目标单测在宿主独立复跑 **`Ran 1 test in 0.060s — OK`**（云端 `locked_venv` 复跑 **`Ran 1 test in 0.026s — OK`**），随后监工在恢复权限后的宿主最终工作树执行全量 `.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -q` 实测完整通过：**`Ran 787 tests in 912.512s — OK`**（`rc=0`，`0 failures` / `0 errors`）。
2. **宿主 Mac 实测结果（Carbon 锁定 6 依赖隔离验证 + 监工独立 `.venv` 实测并列）**：
   - 全量 `787` 项单元测试（`.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -q`）：监工宿主独立 `.venv` 终跑 **`Ran 787 tests in 912.512s — OK`**（`rc=0`，`0 failures` / `0 errors`）；Carbon 宿主沙箱抽跑核心新增与关联单测模块（`test_phase2_batch1_infra` `11` 项 + `test_phase2_conservation` `8` 项 + `test_phase2_batch0_pdf_compact` `5` 项共 `24` 项，以及权限恢复后的 `test_phase1a_regressions`、`test_revision_publication`、`test_skills_and_layout_guards` 等）**`OK`**（仅文件夹沙箱拦截 `/Applications/Google Chrome.app` 跳过 1 个浏览器子进程用例，在监工标准宿主 `.venv` 全量终跑中完整运行通过）；
   - `scripts/quality_check.py`：Carbon 宿主隔离 `382.4s` **`RC=0`（PASS）**；监工宿主独立 `.venv` **`RC=0`（PASS）**；
   - `scripts/quality_check_en.py`：Carbon 宿主隔离 `377.2s` **`RC=0`（PASS）**；监工宿主独立 `.venv` **`RC=0`（PASS）**；
   - `scripts/portable_figure_report_checks.py`（`2,927` 项实时 SHA-256）：Carbon 宿主隔离 **`RC=0`（PASS）**；监工宿主独立 **`RC=0`（PASS）**；
   - `scripts/verify_phase2_conservation.py --verify --mode baseline`：Carbon 宿主隔离 **`RC=0`（PASS）**；监工宿主独立 **`RC=0`（PASS）**；
   - `scripts/stage_pages.py`（构建离线 Pages 包 + `--check` 校验 `14,596` 条本地链接）：Carbon 宿主隔离 **`RC=0`（PASS）**。
3. **云端 `locked_venv`（严格锁定 6 依赖，断言 `import pypdfium2/fitz/bs4 -> ModuleNotFoundError`）全套实测**：
   - `quality_check.py`（**`RC=0`**）、`quality_check_en.py`（**`RC=0`**）、`portable_figure_report_checks.py`（**`RC=0`**）、`verify_phase2_conservation.py --verify --mode baseline`（**`RC=0`**）、`stage_pages.py` 构建 + `--check` `14,596` 条链接（**`RC=0`**）；
   - `scripts/run_portable_ci.py` 全部前置门禁（章节锚点、84 篇双语顶栏、双语 `style_lint --strict`、双语便携课程主页、6 幅 README SVG、Node 6 个交互式浏览器实验室、251 项上游锁表、基准与对照表、双语对齐审查、图表证据、全双工回放、音频清册、证据台账与行号检查、338 题目录与追踪、Quickstart、全部 `19` 章实验脚本、`3` 个附录核验器、`18` 个音频清单核验）：**`77.3s` 全部 `OK`（`RC=0`）**；
   - 全量 `unittest discover -s tests -p 'test_*.py' -v`：**`Ran 787 tests in 680.811s`**，其中 **`785` 项通过**（含实时 Chromium 渲染用例 `test_live_chromium_open_compact_eliminates_blank_page_orphan_lead_and_h4_inversion ... ok` 与 `test_quickstart_whole_module_provenance_fail_closed ... ok`），`1` 项按设计跳过（`test_cjk_font_discovery_idempotent_and_spot_layout_zero_defects`，Linux 容器不含 macOS 创作字体 `PingFang SC`），唯一 `1` 项失败 `test_lab_grid_and_chapter_totals` 系云端容器子 `bash` 启动脚本自动切至 `cwd=/working_dir` 的已知镜像环境边界（与 Batch 0 同因，在宿主 Mac 仓库 `cwd` 下无此问题）。
