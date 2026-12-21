# Phase 2 Batch 0 施工与终验报告（守恒基线护栏 + PDF `open-compact` 版面根因最小修复 + 双卷正式 PDF/UA-1 重编）

- **基线提交与分支状态**：唯一分支 `main`，`HEAD = origin/main = 2996be9d7783c6b91d8f0bc5caae68a6d82cb4c6`（父提交 `462a4d3fbf1a439c8fbf0baa17b0a2b2190c9218`），工作树仅含 Batch 0 授权文件，未执行任何 `git add / commit / push / branch`。
- **施工范围与红线核验**：
  - **零**章节拆分、挪移或重编号；**零**教材正文、习题、题号、配图 PNG、定量 JSON、音频 WAV、`SOURCES.lock.json`、三份证据账本（`paper_readings.tsv` / `catalog_readings.tsv` / `claim_readings.json`）及双语站点生成物（`site/`、`site_en/`）修改；
  - **零** `requirements.txt` 修改：全部新增脚本与单元测试 100% 仅依赖仓库锁定的 6 个零 GPU 包（`numpy`、`matplotlib`、`Markdown`、`pypdf`、`pillow`、`fonttools`）与 Python 标准库，**零**顶层或隐式 `pypdfium2` / `fitz` 导入；
  - **零**既有单元测试修改或断言弱化（`tests/test_build_site_and_pdf.py`、`tests/test_phase5_pdf_regressions.py` 等既有 73 个测试模块均为 `0` 行改动）。

## 1. 工作树范围、Diff 统计与文件 SHA-256 清单

- **已跟踪文件 `git diff --shortstat`**：`3 files changed, 132 insertions(+), 1 deletion(-)`
  - `scripts/build_pdf.py`：`+132 / -1`（严格限定于 `data-pdf-mode="open-compact"` 版面与短表题标记范围）
  - `dist/omni-lm-tutorial.pdf`：`Bin 41400320 -> 41399646 bytes`（`-674 B`）
  - `dist/omni-lm-tutorial-en.pdf`：`Bin 40093200 -> 40064875 bytes`（`-28,325 B`）
- **`git status --short` 全量工作树清单（3 项已跟踪修改 + 5 项 Batch 0 新增文件，无任何临时分片或编外文件）**：

| 路径 | 工作树状态 | 字节数 | 行数 / 变更 | SHA-256 |
|---|---|---:|---:|---|
| `scripts/verify_phase2_conservation.py` | `??` 新增 | `63,581` | `1,458` 行 | `fd19ddcb7b36db5e37c871122a92b4a05312e5b885a4d50069d933c9ff0f3cc4` |
| `reports/phase2_conservation_baseline_2996be9.json` | `??` 新增 | `2,116,819` | `55,154` 行 | `139a89c2e8f121a6fa9c6a6a5391cece1640d7192c8d1a1fa18cfd3007b20cb7` |
| `tests/test_phase2_conservation.py` | `??` 新增 | `24,366` | `508` 行（`8` 测试） | `bb16145a5604bb6d250d3b243e435e97b4bf55c22d8ee57a06b5eeb09c4b70ff` |
| `scripts/build_pdf.py` | `M` 修改 | `212,654` | `+132 / -1` | `357427680ab9ff895335c77801e976a9788f76462f7bd487980271940306e578` |
| `tests/test_phase2_batch0_pdf_compact.py` | `??` 新增 | `28,310` | `598` 行（`4` 测试） | `4afccf9408fe31e6281adc9babd6cc5f6321a20385319cade929402d8a191660` |
| `dist/omni-lm-tutorial.pdf` | `M` 重编 | `41,399,646` | 二进制（`-674 B`） | `ddcba00d145508fe4be07daaf71cb3343216ba555aeab74b3973e112fb7930b6` |
| `dist/omni-lm-tutorial-en.pdf` | `M` 重编 | `40,064,875` | 二进制（`-28,325 B`） | `2748ae65ccf9f433f2dc9f11a1d355072e778b63bc0a1bba640ee06c8f359fdc` |
| `reports/carbon_phase2_batch0_log.md` | `??` 新增 | 本终稿报告 | Batch 0 终验记录 | 宿主实盘核验 |

## 2. Part A：Phase 2 守恒基线护栏与对抗单测

- **程序化黄金指纹**（`reports/phase2_conservation_baseline_2996be9.json`，由 `scripts/verify_phase2_conservation.py` 直接从 `2996be9` 干净树生成，内置自校验哈希 `fingerprint_sha256 = 97621b1a8a3b9dab9b501c316a4425a78210efc8968a84bb59505400023fe172`）：
  - 主教材与配套规模：`25` ZH + `25` EN 主教材章节（`book_manifest.json` 25 条）、`8` ZH + `8` EN 研究手册、`6` 个浏览器交互实验室；
  - 公式守恒：每语种 `549` 个 `\tag{...}`（`548` 个数字标号含 `4-27a` + `1` 个符号标号 `c-k` 位于 `20_appendix-symbols-math.md:45` / EN `:47`），以及每语种 `709` 个独立 `$$...$$` 展示公式块（`548` 带标号 + `161` 无标号归一化数学体 SHA-256 多重集）；
  - 习题与折叠块守恒：每语种 `338` 个 `<a id="eXX-YY"></a>` 习题锚点，完整绑定题干哈希与 `3` 个 `<details>` 折叠块（每语种 `1,014` 个习题折叠块 + `17` 个正文折叠块 = `1,031` 个 `<details>`）；
  - 代码桩、图表与音频守恒：`20` 个 `codes/chapters/*/student/stubs.py` 共 `48` 个 `def todo_*` 函数（均在函数体顶层直接 `raise StudentTodoError`）及文件 SHA-256；`169` ZH + `169` EN PNG 配图（1-to-1 章节归属与 SHA-256）与 `99` 份 `codes/chapters/*/reports/figure*.json`；`18` 份合成音频 `MANIFEST.json`（`36` 个精确 `gain_groups`、`112` 个合成 WAV）+ `9` 个实录 `assets/audio/real_voice/*.wav`（共 `121` 个 WAV SHA-256）；
  - 外部源码锁与证据账本守恒：`251` 条 `codes/chapters/ch00/SOURCES.lock.json` 40 位 commit SHA 锁定仓库；`1,131` 条证据锁（`863` 条 `paper_readings.tsv` + `176` 条 `catalog_readings.tsv` + `92` 条 `claim_readings.json`）。
- **现树零漂移核验**：`--verify --mode baseline` 与 `--verify --mode migration` 在 `2996be9` 现树上均零漂移 `PASS`。
- **8 组正反与红队 PoC 对抗单测（`tests/test_phase2_conservation.py`）**：覆盖丢失数字/符号公式 tag、保持 549 个 tag 不变篡改公式右端、丢失或非法注入无标号 `$$`、替换 1 道题干或对调答案、跨章错分配图或篡改 1 像素、篡改定量报告 JSON / `todo_*` 死代码绕过 / WAV / 锁表 / 证据账本行号越界 / 伪造 `approved_deltas` ID、以及合法跨章重排重编号正例与 macOS `._*` AppleDouble 噪声免疫。

## 3. Part B：`scripts/build_pdf.py` `open-compact` 版面最小修复与 `.venv` 可移植回归单测

- **真实 Chromium `156.0.8078.159` 复现定位与最小修复（仅作用 `data-pdf-mode="open-compact"`）**：
  1. **解除长方法论导语与紧随宽表/长列表/代码块的跨页巨块捆绑**：通用打印规则 `details > p:has(+ table), details > p:has(+ ol), details > p:has(+ ul)` 与 `p:has(+ pre)` 的 `break-after: avoid; break-inside: avoid;` 会把 `open-compact` 内 9 句长导语与 9 行宽表焊成不可拆巨块，在 `ReproA`（`k=13` 单行前置块）中把 `<summary>` 从第 3 页推至第 4 页（第 3 页底留白 `>40%`，总页数膨胀至 `5` 页）。修复后仅对 `open-compact` 解绑长段 `break-after/inside: auto`，并用栈平衡扫描器 `_mark_open_compact_short_leads()` 仅对 `<=90` 字符的粗体/冒号短表题标注 `.tutorial-compact-short-lead` 保留 `break-after/inside: avoid`；`ReproA` 恢复第 3 页起排（第 3 页底留白 `<10%`，总页数 `4` 页）。
  2. **消除外部单句导语页底悬孤**：新增 `p:has(+ details[data-pdf-mode="open-compact"]) { break-after: avoid; }`，`ReproB`（`21` 个单行前置块）中原本孤立在第 3 页底（`y = 62.7pt`）的外部单句导语与 `<summary>` 同步移至第 4 页顶（`782.7pt -> 750.4pt`），而 18 行长外部段落仍保持自然内部分页（页底留白 `3.0%`）。
  3. **修正内部小节标题字号倒挂**：`details[data-pdf-mode="open-compact"] h2, h3, h4` 统一设为 `9.5pt`（实测 `9.495pt`，无下边框，`break-after: avoid`），消除原先 `11.62pt–14.62pt` 大于父级 `<summary>`（`9.00pt`）的视觉层级倒挂。
- **零 `pypdfium2` 可移植回归单测（`tests/test_phase2_batch0_pdf_compact.py`，`4` 个测试方法）**：纯用 Python 标准库与 `pypdf` 验证 DOM 标记隔离、CSS 级联优先级、`/Details -> /Sect` 与 `/Summary -> /P` PDF/UA 语义归一化、A4 版心坐标字号与留白几何断言，在无 `pypdfium2` 的 `.venv` / CI 环境中可直接运行。

## 4. 独立红队审计 7 项加固闭环记录

1. **`_COMPACT_LEAD_BEFORE_BLOCK_RE` 跨段边界加固（`scripts/build_pdf.py`）**：将 `<p>` 体约束为 `(?:(?!</?p\b).)*?`，确保 `<p>长引言...</p><p><strong>短表题：</strong></p><table>` 中的短表题不被前一段吞并漏标。
2. **嵌套 `<details>` 深度栈扫描（`scripts/build_pdf.py`）**：`_mark_open_compact_short_leads()` 改用 `<details>` 深度栈配对开闭标签，确保嵌套普通 `<details>` 既不提前截断外层 `open-compact`，也不被误注入 `.tutorial-compact-short-lead`。
3. **迁移态无标号 `$$` 公式双向守恒（`scripts/verify_phase2_conservation.py`）**：`--mode migration` 同时拦截无标号 `$$` 公式丢失与未授权新增注入。
4. **`approved_deltas` 真实性校验（`scripts/verify_phase2_conservation.py`）**：强制校验每个获批 delta ID 必须真实存在于基线或现树，拒绝伪造占位 ID。
5. **`student/stubs.py` 顶层 `raise` 与文件哈希锁定（`scripts/verify_phase2_conservation.py`）**：要求 `def todo_*` 函数体顶层直接 `raise StudentTodoError`（阻断 `if False: raise StudentTodoError` 死代码绕过），并在迁移态同样校验 `stubs.py` 文件 SHA-256（因 `codes/chapters/ch00..19` 在 Phase 2 冻结不动）。
6. **迁移态习题 `<summary>` 与授权目标章绑定（`scripts/verify_phase2_conservation.py`）**：迁移态保留习题 `<summary>` 哈希，并按 `reports/carbon_phase2_chapter_mapping_2026-12-21.json` 校验每道题仅可落入对应源章的授权目标章且题号前缀与目标章号严格一致。
7. **迁移态映射表必填、证据行号越界与音频增益组集合锁定（`scripts/verify_phase2_conservation.py`）**：迁移态强制要求映射 JSON 存在，校验 `paper_readings.tsv` / `catalog_readings.tsv` 的 `path:line` 文件存在且行号不越界，锁定 `claim_readings.json` 的 `document` 与双语 `text_sha256`，并锁定 `36` 个合成音频 `gain_groups` 精确集合。

## 5. 双卷正式 PDF/UA-1 正规重编指纹与留白审阅对比

因 `scripts/build_pdf.py` 更新，`pdf_source_digest` 由 `560849b048f7` 变为 `62c7aee7fc54`，`pdf_en_source_digest` 由 `e21a8ea8b72b` 变为 `6f6ce9d09833`；`site_source_digest = d27726abfdae` 与 `site_en_source_digest = 6dd68424c94c` 100% 未变。按官方无 `--fast` 同源字体（`STHeiti` / `HelveticaNeue` / `Menlo`，零康熙部首）路线正规重编双卷正式 PDF/UA-1：

| 指标 | 中文 `dist/omni-lm-tutorial.pdf` | 英文 `dist/omni-lm-tutorial-en.pdf` |
|---|---|---|
| 字节数（KiB / `< 50 MiB` 门禁） | `41,399,646 B`（`40,429.3 KiB`，较基线 `-674 B`，PASS） | `40,064,875 B`（`39,125.9 KiB`，较基线 `-28,325 B`，PASS） |
| 文件 SHA-256 | `ddcba00d145508fe4be07daaf71cb3343216ba555aeab74b3973e112fb7930b6` | `2748ae65ccf9f433f2dc9f11a1d355072e778b63bc0a1bba640ee06c8f359fdc` |
| 总页数（相对 `2996be9`） | `1,294` 页（与基线 `1,294` 页零漂移） | `1,350` 页（与基线 `1,350` 页零漂移） |
| `/SourceDigest` | `62c7aee7fc54` | `6f6ce9d09833` |
| `/HTMLInputSHA256` | `5c5cbe074946becd52f60381ee65d03a1e81a959b3a542d8348f1df64439f593` | `810b776e9697dbec33144688bc678bbccc6ff13ffc53470c1f349da2e6ced58b` |
| `/BuildDate` & PDF/UA 根属性 | `2026-12-21`，`Marked=True`，`StructTreeRoot=True`，`Lang=zh-CN`，`XMP=True` | `2026-12-21`，`Marked=True`，`StructTreeRoot=True`，`Lang=en-US`，`XMP=True` |
| 结构化标签与 CTM | `/Formula=22,182`，`/ActualText=22,182`，`/LBody=4,712`，`/RoleMap=2`，`min_CTM=0.7500` | `/Formula=21,336`，`/ActualText=21,336`，`/LBody=4,734`，`/RoleMap=2`，`min_CTM=0.7500` |
| 书签层级、TOC 回填与链接 | `25/156/451`（共 `632`，各章与附录落页 `0` 漂移），`toc_pages_stamped=632`，`4,015` 内链 + `1,696` 外链 | `25/156/451`（共 `632`，各章与附录落页 `0` 漂移），`toc_pages_stamped=632`，`4,022` 内链 + `1,726` 外链 |
| `fitz` 留白审计（监工宿主独立复核） | `>65%` 留白 `14` 页，与 Phase 1 基线同集合、零恶化 | `>65%` 留白 `8` 页 `(261,317,571,620,752,1065,1182,1350)`，与 Phase 1 基线同集合、零恶化 |
| `pypdfium2` 留白审计（云端像素复核，`p>5`） | `>65%` 留白 `13` 页（`17,35,144,249,490,548,596,788,850,960,1131,1252,1294`），`mean 6.53% / med 3.82% / P90 14.19% / P99 61.39%`（基线 `13` 页，`6.97% / 4.30% / 14.78% / 62.06%`） | `>65%` 留白 `8` 页（`261,317,571,620,752,1065,1182,1350`），`mean 6.29% / med 3.82% / P90 13.64% / P99 49.52%`（基线 `8` 页，`6.65% / 4.30% / 13.98% / 51.39%`） |

## 6. `.venv` 门禁与全量 `775` 项单元测试验证记录（执行侧与监工独立复核并列）

全仓现共 `75` 个测试文件、`775` 个测试方法（Phase 1 基线 `763` + `tests/test_phase2_conservation.py` 新增 `8` + `tests/test_phase2_batch0_pdf_compact.py` 新增 `4`）：

1. **守恒双模门禁（`scripts/verify_phase2_conservation.py`）**：
   - 执行侧宿主纯 `.venv`（`python3 -S` 隔离，先断言 `import pypdfium2 -> ModuleNotFoundError`）与云端镜像实跑：`--verify --mode baseline` `PASS`（`rc=0`），`--verify --mode migration` `PASS`（`rc=0`）；
   - 监工宿主 `.venv` 独立复核：`baseline` / `migration` 均 `PASS`。
2. **新增专项单测（`.venv` 零额外依赖可运行）**：
   - `tests.test_phase2_conservation`（`8` 项）：执行侧宿主纯 `.venv`、云端环境与监工宿主 `.venv` 独立实测均 `8/8 OK`；
   - `tests.test_phase2_batch0_pdf_compact`（`4` 项）：云端真实 Chromium 实跑 `Ran 4 tests in 5.181s — OK`（`0` skip）；执行侧宿主纯 `.venv` 文件夹沙箱内 `3` 项纯逻辑/`pypdf` `ok` + `1` 项因沙箱拦截 `/Applications` 优雅 `skip`（无任何 `ModuleNotFoundError`）；监工宿主标准 `.venv` 独立实测 `4/4` 通过。
3. **双语发布门禁与便携摘要核验**：
   - `scripts/quality_check.py`：执行侧宿主纯 `.venv`、云端与监工宿主独立实跑均 `RC=0`（`QUALITY CHECK PASSED: 25 authored chapters, 8 research handbooks, 169 ZH figures & 99 reports, 6 labs, 112 WAVs (162 site players), 338 exercises, 548 equation tags, 251 lockfile repos, site/ & dist/omni-lm-tutorial.pdf verified.`）；
   - `scripts/quality_check_en.py`：执行侧云端同字节 PDF 实跑与监工宿主独立实跑均 `RC=0`（`ENGLISH QUALITY CHECK PASSED: 84 language-bar docs, 25 EN chapters, 8 EN handbooks, 169 EN figures & 99 reports, 338 exercises, 548 equation tags, 162 site_en players, site_en/ & dist/omni-lm-tutorial-en.pdf verified.`）；
   - 便携发布检查（`2,927` 摘要门禁）：监工宿主独立实测 `PASS`。
4. **全量 `775` 项 `unittest discover` 实测（诚实区分各环境边界）**：
   - **监工宿主 `.venv` 独立全量实跑**：`.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -q` -> **`Ran 775 tests in 792.583s — OK`（`rc=0`，全绿通过）**；
   - **执行侧宿主纯 `.venv` 分段实测**：PDF 重编前排除 4 个 `TestCompiledReleasePdfContracts` 的 `771` 项中，首轮内联 `-S` 因未将 `PYTHONPATH` 传入 `chapter_anchors.py` 子进程致 `770/771` 通过，补齐 `/tmp/pure_venv_python` 子进程隔离包装器后 `test_chapter_anchors_check` 复测 `ok`；
   - **执行侧云端镜像重编后全量实跑**：`Ran 775 tests in 569.678s` 中 **`774` 项通过（含重编双卷正式 PDF 的 4 项 `TestCompiledReleasePdfContracts` 单独复跑 `Ran 4 tests in 396.771s — OK`）、`1` 项失败**——唯一失败项 `test_revision_handbooks.TestOtherHandbooks.test_lab_grid_and_chapter_totals` 系云端容器子 `bash` 启动环境将默认 `cwd` 切至 `/working_dir`（找不到相对路径 `assets/readme/lab/lab02_delay_pattern_tmrope.html`）的云端镜像环境边界所致，并非真实产品代码缺陷（该测试在执行侧宿主 Mac 与监工宿主 `.venv` 全量实跑中均 `OK`）。
