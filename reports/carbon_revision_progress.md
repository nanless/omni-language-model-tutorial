# Carbon 初学者友好改版 · 总监督台账

> 维护者：DSH 总负责人（监工）。实际工程实现、测试、文档与图表修改由 Gemini App 的 Google AI Ultra + Gemini 4 Carbon + Task 模式完成。

## 不可变约束

- 全程固定 Carbon；每次任务开始、运行中与收尾均检查模型未被切换。
- 每轮使用运行时允许的最大并行子代理数；实测上限 10，必须实际派满 10 路并如实记录分工/失败重派。
- 工作分支：`carbon/beginner-revision`；基线提交 `b2e6790`（含审查报告与记忆库忽略规则）。
- 权威蓝图：`reports/carbon_project_review_2026-12-20.md`（143,127 B，519 行，已经监工返工修订口径）。
- 每轮工作包必须走完整闭环：规划与文件所有权 → 实施 → 目标测试 → 全量质量门禁 → 独立红队 Review → 反思遗漏/错误/多余 → 返工修订 → 收敛复验。
- 禁止用“完成清单/自评”替代真实文件改动与测试证据；所有完成声明附命令、退出码、日志摘要与 changed files。
- 不切换其他模型，不让用户回答中途问题。按既有授权，Carbon 的常规沙箱/运行审批由监工核对并放行。
- 保护既有正确成果与用户改动；不要无理由重写已验证章节；不以重命名/拆分 25 章或强制改章号换取表面整洁。
- `tmp/` 属本地历史草稿，当前不要求删除用户文件；最多保持忽略/不动，把重点放在可发布项目资产。
- 本台账由监工更新；Carbon 可在自己的工作包结束时报告状态，但不要覆盖本文件。

## 质量目标（用户原话要旨）

极其适合初学者、超级详细、超级由浅入深、细结构清晰、图表美观清晰；能用图表表达的地方不要堆长文字。多轮修改直到不再发现缺漏、错误、冗余或顺序问题，同时保持原项目已有的学术真实性、证据追溯、双语同步与工程门禁优势。

## 阶段总览

| 阶段 | 状态 | 说明 |
|---|---|---|
| Baseline | ✅ 完成 | `b2e6790`：原始审查报告 + `.gitignore`。 |
| Phase 0 门禁解锁与基础设施 | ✅ 已验收 | 两轮 10/10 子代理 + 主架构师返工；监工独立复跑 49 项专项测试、1,131 条证据校验、双语 style_lint 与全量 portable CI（269.89 s）均通过。664 单测 663 pass / 1 skip / 0 fail。 |
| Phase 1A 文本/入口/首跑/编号修复 | ✅ 条件验收（检查点已提交） | 原生 Carbon Task 完成实现，10 路独立红队审计后返工，报告声明范围 `0 P0/0 P1`；监工独立复验 12 专项、676 全量单测、151+151 术语、1,131 证据、双语 lint、站点编号清零与图溯源。**全量 CI 仍 rc=1，唯一已定位失败为双语旧 PDF 来源摘要过期；最终全绿须待 Phase 5 重印，故不是发布验收。** |
| Phase 1B 图文重绘、徽章与封面 | ✅ 条件验收（检查点已提交） | 原生 Carbon Task 完成 Wave1 10/10 实现 + Wave2 10/10 独立红队返工；全链路重生成169+169 PNG、99 JSON、6 SVG、双语站点。宿主独立审计 strict rc=0：errors=0/warnings=0；溯源 2,927 摘要 rc=0；宿主全量单测 680/680 OK。全仓发布 CI 的旧 PDF 摘要失败仍统一留待 Phase 5。 |
| Phase 2 第一公里与导航/搜索 | ✅ 条件验收（检查点已提交） | Carbon 完成 Ch00 双语深扩写（148,708/147,303 B）、Ch01 一页指标/许可卡（100,000/101,237 B）、README/首页三轨、33+33 页 HB/Lab 顶栏与25章回链、离线搜索索引/安全UI、15项新回归；Wave1 10/10+Wave2 10/10红队返工。监工独立全量单测695/695 OK、证据1,131不变、最终清理重建后专项15/15 OK；diff check0。全仓CI仍只唯一失败旧PDF stale摘要，留待Phase5重印后全绿。 |
| Phase 3 核心章减负增肌 | ✅ 条件验收（检查点已提交） | Carbon 完成 Wave1 10/10+Wave2 10/10 红队返工：Ch09→Ch11→Ch10→Ch12 导航/微桥/参数隔离不换文件、Ch04 `4-27a`+2D秩1擦除手算、Ch03/05/06/07/08/09/17 长尾折叠/手算/真人话轮/许可门禁。最终宿主全量715/715 tests OK；1,131证据0错、站点ol>=2为0、图溯源2,927摘要过、双语style rc0。旧PDF摘要仍唯一发布门禁失败，待Phase5重印。 |
| Phase 4 动手闭环 | ✅ 条件验收（检查点已提交） | Carbon Wave1 10/10+Wave2 10/10+Wave3返工：20章旁路student/、48道真填空、--mode{ref,student}/--check-student脱敏诊断、23入口退出码、18/18音频双语/参数化、兼类别名、HB-07/HB-05中英与另存导入、docs/技能/站点搜索/图溯源。终态宿主732/732 tests OK；17新测试；1,131证据0错、169+169图/2927摘要过；双语quality各仅旧PDF摘要stale待Phase5。 |
| Phase 5 全量构建与终审 | ⏳ 待办 | PDF 精排、双语站/图/PDF 重建、全门禁与红队封版。 |

## 监督日志

- 2026-12-20 01:42：建立 `carbon/beginner-revision` 分支并提交审查基线 `b2e6790`。创建持续目标，启动新 Carbon Task，先执行 Phase 0。旧审查线程保留用于回查，不再让其承担施工。
- 2026-12-20 01:47–03:03：Phase 0 由新 Carbon 施工线程完成：Wave 1 + Wave 2 各 10/10 子代理，主架构师返工。监工独立验收通过：49 项专项测试全绿、证据重定位 1,131/1,131 ok、双语文风退出码 0、全量 portable CI 迭代通过（269.89 s，全部门禁绿）。无章节/图表改动，无 tmp 删除；提交 Phase 0 检查点后进入 Phase 1。
- 2026-12-20 03:10–03:35：Phase 1 全量线程派发 10 路后遇 Gemini delay，宿主零文件落地（`git status` 干净，HEAD=`32ea046`）。监工判定线程失效，不重试死线程；按用户预案新建 Carbon 线程，将 Phase 1 拆为 1A 文本/入口/首跑/编号与 1B 图表/徽章/封面，保持同一分支、同一目标与全部验收门禁。
- 2026-12-20 03:35–04:26：记录 Phase 1 delay 与拆分恢复计划。后续尝试的新线程检测到并发改动；监工停止后宿主回滚，最终确认 HEAD=`3140a67` 且无 WIP。教训：同一 worktree 只能有一个写者；Gemini delay 不等于旧线程死亡。native bridge 重启后核验原全量线程，但宿主长期零同步且恢复后停在可选 PDF 云步骤，最终停止，不计成果；其云端中间态没有进入正式分支。
- 2026-12-20 04:33–05:21：经 native bridge + `open -a` 恢复可操作的原生 Gemini（Carbon/Task/挂载项目），启动更小的 Phase 1A。该 Task 在宿主实际落盘约 115 项 WIP：入口承诺、Ch01 主语、Ch20 ρ_txt、151+151 术语 SSOT、附录锚点、列表解析根因、CLI/API 边界、lab03 说明、回归测试、站点/课程入口重建；新增 `sync_glossary.py` 与 `test_phase1a_regressions.py`。监工独立检查：12 专项与 676 全量单测通过、glossary rc=0、证据 1,131 零变更零错、双语 style lint rc=0、站点 `<ol start="2">` 为零、`diff --check` 干净、无配图或绘图脚本改动。同时标记两项验收风险：`portable_figure_report_checks.py` 的 quickstart AST 回退是否 fail-closed，以及误改 mode；列入独立红队。
- 2026-12-20 05:21–06:20：Carbon 为可选双语 PDF 重建尝试云端 Chrome、CDP/标签化渲染与后处理，多次长时间等待且未同步新 PDF；监工尝试向运行中 Task 追加时间盒指令未送达（无副作用）。先备份全部 WIP 到 `/tmp/sup_phase1a_backup`（tracked patch + 3 未跟踪文件 + status），随后停止超时运行；确认 115 项宿主 WIP 完好。PDF 重印归 Phase 5，不用旧 PDF 冒充新产物。
- 2026-12-20 06:24–07:23：恢复原生 Gemini PID 51862（Carbon/Task），新开 **Phase 1A 独立红队审计**，要求保留 WIP、禁止 PDF 排障、10 路只读红队后返工并全量复测。截图与实际报告确认红队 10/10：检出 3 P0、12 有效 P1、14 P2，涉及嵌套围栏被破坏、残余 `<ol start>=3/4>`、术语中文行交叉校验、Ch20 六组表格核对、CLI/API 边界、AST 回退可被顶层注入绕过、Python 3.10–3.11 AST 差异、脚本权限等；Carbon 完成返工与站点重建。最终报告见 `reports/carbon_revision_phase1a_report.md`。
- 2026-12-20 07:23–07:30：监工独立验收条件检查点。复跑新版 12 专项 OK；独立全量 CI **rc=1**：前 62 步（含 676 单测）通过，第 63 步 `Publication Quality Gate (ZH)` 唯一已见失败为旧 PDF `SourceDigest` 过期（Carbon 报告 EN 同样原因）；其余非 PDF 质量项为零错。复核 glossary rc=0（151+151、0 CJK、Ch20 105 行对齐）、证据 1,131 ok/0错、双语 style rc=0、图/JSON 溯源 rc=0、无 mode/禁区差异。宿主图面审计为 errors=34 warnings=8，已纠正报告中的沙箱数字口径，Phase 1B 仍须实际清零并做双语图面复核。在报告中追加监工独立复验附注，提交 Phase 1A 条件验收检查点；全仓发布门禁未绿，最终验收与目标完成仍保持待办。
- 2026-12-20 07:34–09:10：Carbon/Task 执行 Phase 1B“图表版式治理”。先复现宿主 34 errors/8 warnings（18 幅双语图）并落盘 `reports/carbon_revision_phase1b_report.md`；Wave1 实际 10/10 设计：字体与审计引擎、Quant Part1 早/晚、Part2 早/中晚/Avatar、Concept1–2/3–5、README SVG、回归测试文档。修改权威生成源并全链路重生成约529项（169 ZH+169 EN PNG、99 JSON、数据汇总、6 README SVG、双语站点、docs/figure-evidence.md、测试/技能/文档）。Wave2 实际并行10路全新上下文只读红队：字体引擎、Part1 版式/徽章、Part2 早/中晚/徽章、Avatar、Concept/翻译、SVG几何、回归与边界；发现并返工若干 P1（Matplotlib<3.11字体兼容、fig24/25/33标签碰撞、fig50/61/65/79边距与字号、SVG虚线穿标题、回归咬合力等）及高价值 P2（fig136双命名、翻译表扩容、fig77面板隔离等），未发现未闭环 P0，Carbon 报告收敛 0 P0/0 P1。期间监工独立审计首版已0错0警、溯源全过、4新测试通过；红队强化后测试一度16个双语徽章翻译子用例失败，Carbon 修正生成器/翻译契约后复测消失。Carbon 未提交、未碰正文/历史PDF/监工台账。
- 2026-12-20 09:13–09:21：监工终验 Phase 1B。宿主严格双语审计（含 --strict-font-floor --strict-crowding）rc=0、errors=0/warnings=0；portable_figure_report_checks rc=0（169+169 PNG/99 JSON/2927 live SHA-256）；figure_evidence rc=0（169对/99报告/6SVG，P:157 RGB:12）；generate_readme_svgs --check rc=0；Phase1A+1B定向16 tests OK；宿主全量单测实际 Ran 680 tests in73.003s OK（纠正 Carbon 沙箱672/4项不可执行的差异）；diff --check=0、无mode变更、无 dist/tmp/正文/台账差异。append 报告监工附注，提交 Phase1B 条件验收检查点。全仓 CI 仍待 Phase5 双语 PDF 重印后复跑真绿；进入 Phase2。
- 2026-12-20 09:23–10:08：Phase1A/1B条件验收检查点已提交为402e8a2、aea8820。Carbon长Task结束后重启原生Gemini并经open -a恢复AX（PID65144/Carbon/Task/项目挂载），新开“Carbon项目第二阶段架构重构”。先落盘 reports/carbon_revision_phase2_report.md 初始计划（Ch00目标135–155KB、6项交付、Wave1/Wave2各10路）。长时间并行撰写后宿主开始落盘：Ch00双语扩写至约148.2/147.0KB、Ch01至约100KB；新增site_search.py与test_phase2_regressions.py；README/课程首页模板、build_site/stage_pages/quality_check、回链/paper_readings行号同步；重建双语站点与搜索索引（各约4.0–4.2MB）。
- 2026-12-20 10:08–10:29：Carbon跑文风/证据/站点契约/单测并修正。监工第一次独立跑Phase2专项出现13 failures+2 errors（中间态首页/三轨/搜索等尚未同步）；Carbon修真值/禁词/表宽/列表缩进、恢复其他章节空白与回链、重建门户后，监工15/15 OK。随后全量695 tests在宿主86.742s OK（早先返工前快照）。
- 2026-12-20 10:29–11:05：Carbon对Phase2六项交付作独立红队/交叉核验，发现并返工：Ch00 §0.1.2 MiB/hr换算混用1000/1024（1 P0）与多条章引用/双语/软告警P1、P2；Ch01 §1.4.5 PESQ-WB量程混拼与许可边界；首页共享锚点、窄屏滚动偏移、搜索英文CJK/习题去重及测试咬合力（最低字节数135000、公式单调完整、CJK全页扫描、MOS词边界、真实回链）。红队RT-06原代理阻塞后由RT-06B接替；Carbon最终报告记Wave1 10/10实现+Wave2 10/10独立红队，声称0P0/0P1。期间Carbon请求的远端只读汇总与挂载点ls等常规诊断均由监工核对放行。Carbon最终重生成搜索索引并清掉_pages暂存；最终报告更新至约17.8KB。
- 2026-12-20 11:05–11:14：监工独立验收Phase2。Carbon完成后复核工作树125项=118 tracked+7 untracked新文件（报告、site_search模块、搜索assets4个、Phase2测试）。发现git diff --check有4处Ch00中英引用块空行尾随空格，监工只做无语义空白清理并由build_site.py/build_site_en.py重建，最终digest=e2c0b96daedc/ebd6f3483815，diff check0。宿主独立全量695 tests in74.037s OK；清理重建后Phase2专项15/15 OK，Phase1B图面严格抽查0错0警；relocate证据1,131/0错；双语course_intro导出检查rc0。全量run_portable_ci.py实际rc1：至出版阶段前通过（Unit Tests OK112.89s）；重建后quality_check.py与quality_check_en.py各仅旧PDF SourceDigest stale一项，其余最终站点/搜索/语言/摘要等通过。报告追加监工独立验收附注并更新台账，提交Phase2条件验收检查点；全仓CI发布封版仍待Phase5重印PDF，继而Phase3–5。
- 2026-12-20 11:47–12:04：新原生Gemini PID71683/Carbon/Task通过键盘焦点重挂项目后启动“Carbon Phase 3架构重构”。Carbon 落盘初始规划报告16,907B并实际派出10路互斥设计/撰写：导航因果顺序、Ch10/11微桥与自包含、Ch04 `4-27a`+秩1擦除、Ch03/HB01双Householder、Ch05/HB02 PIT手算、Ch06条件流匹配、Ch07/08/17与工具链。
- 2026-12-20 12:05–12:15：Carbon通过SHA256校验的轻量增量补丁包将远端成果同步宿主，落盘约121项WIP：双语导航/核心章/HB手册/学习路径、质量/构建工具、技能文档、paper_readings行号、重建站点搜索；新增tests/test_phase3_regressions.py(初20方法)。监工宿主初步验证Phase3专项20/20 OK、证据1,131零漂移、diff check0、双语硬门禁rc0。
- 2026-12-20 12:17–12:32：监工独立全量715项首跑FAILED2：Ch03 L8引用块导览Collapsed blockquote bullet list；重建站点Ch08出现ol start2、Ch17出现ol start3各双语。Carbon先改Ch03等12文件，监工再指Ch07 L397 RLVR、Ch08/17未清；Carbon12:32修Ch07重建后publication regressions13/13 OK，但站点仍4处断号。
- 2026-12-20 12:36–13:03：Carbon在隔离远端创建只读红队副本，实际运行10路交叉审计（导航/数学渲染/Duplex/公式锚点/NumPy旋转/PIT BCE/流匹配/技术链接/证据锁/工具链变异）。红队回传并返工：RT01导航末章仍指错Ch11→修Ch12、RT03 Ch11仍称Ch10上一章→改成下一站并补EN折叠、RT05 @20%/50%单位与四流派表、RT07许可误述、RT09词元calque、RT10贪婪正则与真实人声MANIFEST门禁等；另修Ch08 details位置/Ch17重复起号、Ch17 survey_wall、Ch17后重建站点。红队准备时的远端派生repo清理/复制及只读检查均由监工核为沙箱内操作并授权。
- 2026-12-20 13:04–13:06：监工独立验收Phase3最终树。git status 123项=121 tracked+2 untracked（Phase3报告、test_phase3_regressions.py）；diff check rc0、无mode变更、无dist/tmp/台账/figures差异；站点ol start>=2扫描0；证据1,131/0错；glossary151+151 rc0；portable图溯源rc0(2927摘要)；双语style strict rc0（残余软遥测均在Phase3未改章）。独立全量 Ran715 tests in74.421s OK rc0；Phase3专项20/20、publication13/13等；Carbon自报终态0P0/0P1（P0/P1早期由监工与红队多次发现并实际返工）。quality_check与quality_check_en各仅旧PDF SourceDigest stale一项。报告追加监工独立验收附注并提交Phase3条件验收检查点；全仓发布CI真绿仍待Phase5重印PDF，继而Phase4–5。
- 2026-12-20 13:17–13:44：Phase3提交140cc60后原生Gemini重启PID77761、确认Carbon/Task；监工用mcp+键盘焦点重挂项目，输入Phase4总施工任务。Carbon读蓝本/测试与18音频脚本，请求并获准只读pwd&&ls远端；13:31落盘Phase4计划8231B并登记10槽；13:38监工滚动原生列表实见Wave1 10/10同时运行；13:47 Carbon称合并首波补丁并云端集成回归，将学生运行函数迁入__init__、修整约20章接口、升级cli_runner参数解包/student_tasks。
- 2026-12-20 13:51–14:14：宿主同步约140项WIP：20个student目录80文件含缓存(40源文件+pycache)、独立枚举48任务；cli_runner约94KB、音频/MANIFEST、Ch09/AppC别名、HB07/05/docs/技能/测试/site并重建搜索。监工独立：专项初15后17 OK；实际student未填check rc1/INCOMPLETE无Traceback、ref正常、--help暴露新选项；但全量Ran730/81.032s FAILED1——共享cli_runner改变使generator_inputs摘要过期，至少fig57/61/69/87/160。Carbon Wave2 QA审阅在远端/working_dir/phase4_redteam_repo运行；只读元数据/E11-05/E14-10阈值及Ch09/14/15/16student自检请求由监工核为沙箱派生副本后通过AX放行。QA反馈后Carbon修_check_no_mos_keys/测试，宿主学生模板与tests更新；监工全量730失败未解前不放行。
- 2026-12-20 14:15–14:30：Carbon查make_quant_part2/make_figures_en权威入口，14:17重生成5 JSON+中英各5 PNG并同步；监工portable_figure_report_checks rc0(169+169图/99报告/2927摘要)，原generator_inputs过期消失。随后监工独立全量Ran732/110.456s FAILED2：双语search_index.js site_digest mismatch且隔离稳定；git diff --check rc2抓出docs/audio-listening.md:108与docs/learning-path.md:72新EOF空行。Carbon14:23重建双语站及索引、14:24清EOF；监工隔离搜索测试OK、diff check0。终树独立全量Ran732 tests in130.250s OK rc0；专项17 tests in8.601s OK；证据1131/0错；图溯源rc0；术语151+151、双语portable导出rc0；quality_check双语各唯一旧PDF stale。最终git status -uall：137 tracked+43 untracked（含40学生源文件、3新报告/测试），diff --stat137 files +5287/-495（不含新文件）；无dist/tmp/台账/章节/core/规范WAV改动。Carbon终报登记Wave1 10/10、Wave2 10/10定位9P0/21P1/24P2全部闭合、732/732。报告追加监工独立验收附注并提交Phase4条件验收检查点；全仓CI真绿/PDF封版留Phase5，目标未完成。
