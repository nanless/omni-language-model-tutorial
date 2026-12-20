# Carbon Beginner Revision — Phase 1B 图表版式与视觉资产治理施工报告

- **阶段定位**：Phase 1B（图表版式全量清零、24 幅仿真/概念定量图面板级双语显式标记、`fig78`/`fig164`/`fig136` 同名 `Avatar Forcing` 双论文消歧、6 幅首页架构 SVG 可读字号与几何包络治理、全链路 `338` 幅 PNG + `99` 份 JSON + `6` 幅 SVG + 双语静态站确定性重生成、突变硬化回归单测与技能文档同步）
- **宿主分支与基线**：`carbon/beginner-revision`，起始 `HEAD = 402e8a2`
- **边界硬约束核验**：**未执行 `git commit`、未切换分支、未重做 Phase 0 / Phase 1A、未触碰 `chapters/*.md` 与 `chapters_en/*.md` 正文、未重建 `dist/*.pdf`（留待 Phase 5 统一重印）、未触碰监工专属 `reports/carbon_revision_progress.md` 与仓库 `tmp/`**（`git status --porcelain -- dist/ reports/carbon_revision_progress.md tmp/ chapters/ chapters_en/` 实测输出 `0` 行）

---

## 一、宿主实测基线与六大核心治理台账

### 1.1 双语版面审计宿主实测基线与终验收敛对比

在 macOS Sequoia 宿主字体库（`/System/Library/AssetsV2/com_apple_MobileAsset_Font*/**/PingFang.ttc` 全部 24 个 TTC face 幂等注册，与 `audit_figure_layout.py` 共享完全一致的 `PingFang SC` 字形度量）且**零放宽任何审计门限**条件下，实测前后对比如下：

| 审计级别与类别 | Phase 1B 前宿主基线 | Phase 1B 终验实测（含 `--strict-font-floor --strict-crowding`） | 涉及基线图号与根因闭环 |
|---|---:|---:|---|
| `BOX-OVERFLOW` (`ERROR`) | 3 | **0** | `fig45` (`zh`×2, `en`×1)：甘特短条文字移至条外左对齐锚点，拓宽 `+200ms 发声` 甘特段 |
| `TEXT-CLIPPED` (`ERROR`) | 15 | **0** | `fig24, 25, 39, 45, 50, 53, 60, 65, 67, 79, 81`：重构坐标轴视窗包络与标注框锚点，消除左右脊线裁切与贴边 |
| `TEXT-OVERLAP` (`ERROR`) | 5 | **0** | `fig33, 34, 51, 61, 69`：重排散点引线象限、分离近零双柱数值标签、解耦方向角标与说明框 |
| `TICK-OVERLAP` (`ERROR`) | 11 | **0** | `fig25, 48, 49, 61, 75`：紧凑化多分类双行/三行 X 轴刻度文案与字号下限（`>= 8.0 pt`） |
| `TEXT-CROWDING` (`WARN`) | 3 | **0** | `fig25`(`zh`), `fig132`(`zh`,`en`)：拉开相邻柱顶数值间距，上移 `fig132(a)` LSD 单步直达公式与箭头间距 |
| `TICK-CROWDING` (`WARN`) | 5 | **0** | `fig07, 25, 48, 75, 77`：消除 `0.0–2.5 px` 临界刻度拥挤 |
| `FONT-FLOOR` (`WARN`/`ERROR`) | 0 | **0** | 全量 `169 + 169` 幅双语图通过 `--strict-font-floor` A4 有效打印字号硬门禁，同步将 `fig79(b)` 遗留源码 `7.6 pt` 显式升至 `8.0 pt` |
| **总计（`zh=169, en=169`）** | **34 Errors / 8 Warnings** | **0 Errors / 0 Warnings** | 同步修复 `fig93` 集合并集符号为规范 LaTeX `$S \cup M \cup E$` 及散点符号遮挡微瑕 |

### 1.2 24 幅仿真/示意定量图面板级双语认识论标记清单（`ISS-P1-13`）

严格按各面板真实生成核定性（机理仿真 / 蒙特卡洛仿真 / 参数化仿真 / 受控算例 / 分段预算设定 / 教学示意），对单图含实测基准或闭式解析公式的混合图（`fig00, fig18, fig73, fig77, fig85, fig87, fig163`）实施**面板级精准隔离**（实测/解析面板绝不误标仿真），零注入 `ISS-P1-*` 等内部审计代号，且 `99/99` 份分图 JSON 报告 `metrics` / `seed` / `chapter` 保持 **`0` 漂移**：

- **`scripts/make_quant_part1.py`（8 幅）**：
  1. `fig00`：`(a)` 保留物理模态速率阶梯（非仿真）；`(b)` `（机理示意）` / `(Illustrative)`；`(c)` `（典型预算示意）` / `(Typical Budget)`。
  2. `fig14`：`(a)` & `(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  3. `fig15`：`(a)` & `(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  4. `fig18`：`(a)` `（合成波形仿真）` / `(Synthetic Sim.)`；`(b)` `（解析算力对比）` / `(Analytical Cost)`。
  5. `fig19`：`(a)` `（教学示意）` / `(Illustrative)`；`(b)` `（机理模型）` / `(Mechanistic Model)`。
  6. `fig28`：主标题及 `(a)`、`(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  7. `fig31`：主标题及 `(a)`、`(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  8. `fig34`：主标题及 `(a)`、`(b)` `（受控算例 E06-17）` / `(Controlled Toy Case E06-17)`。
- **`scripts/make_quant_part2.py`（16 幅）**：
  9. `fig45`：`(a)` `（参数化仿真）` / `(Parametric Sim.)`；`(b)` `（时序示意）` / `(Timeline Schematic)`。
  10. `fig47`：`(a)` & `(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  11. `fig50`：`(a)` `（分段预算设定）` / `(Stage Budget)`；`(b)` `（蒙特卡洛仿真）` / `(Monte Carlo Sim.)`。
  12. `fig72`：`(a)` & `(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  13. `fig73`：`(a)` `（E16-09 机理仿真）` / `(E16-09 Mechanistic Sim.)`；`(b)` 保留连续时间闭式解析调度与 ELBO 权重剖面。
  14. `fig74`：`(a)` `（机理仿真）` / `(Mechanistic Sim.)`；`(b)` `（模型算例）` / `(Model Calc.)`。
  15. `fig76`：`(a)` & `(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  16. `fig77`：`(a)` 保留 `AudioMarkBench` 基准对比（不误标仿真）；`(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  17. `fig80`：`(a)` & `(b)` `（机理仿真）` / `(Mechanistic Sim.)`（严格保留 `E03-19`、`E03-20` 题号与指标）。
  18. `fig84`：`(a)` `（探针置信度示意）` / `(Probe Illustrative)`；`(b)` `（附录 B E21-10 仿真）` / `(App. B E21-10 Sim.)`。
  19. `fig85`：`(a)` `（蒙特卡洛仿真）` / `(Monte Carlo Sim.)`；`(b)` 保留 Schulman $k_1/k_3$ 闭式解析函数对比。
  20. `fig87`：`(a)` 保留 KKT 闭式位宽解；`(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  21. `fig160`：`(a)` `（E14-14 统计仿真）` / `(E14-14 Stat. Sim.)`；`(b)` `（E14-16 仿真）` / `(E14-16 Sim.)`。
  22. `fig161`：`(a)` & `(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  23. `fig162`：`(a)` `（E15-05 机理仿真）` / `(E15-05 Mechanistic Sim.)`；`(b)` `（机理仿真）` / `(Mechanistic Sim.)`。
  24. `fig163`：`(a)` 保留式 `17-27` McAdams 闭式极点变换；`(b)` `（E17-13 机理仿真）` / `(E17-13 Mechanistic Sim.)`。

### 1.3 `fig78`、`fig164` 与 `fig136` 同名 `Avatar Forcing` 双论文消歧结果（`ISS-P1-12`）

严格对齐第 18 章 `§18.2.2–§18.2.3` 与参考文献 #23、#24，**完整保留两个独立数据点（未合并、未删减）**，并在概念图 `fig136` 同步显式双命名：
- **带空格 `Avatar Forcing`**：Ki et al., **KAIST**, `2026-01`（CVPR 2026, `arXiv:2601.00664`），因果扩散强迫块级交互 **`500.0 ms`**（`fig78(a)`：`Avatar Forcing\n(KAIST 26-01 · 因果块)` / `Avatar Forcing\n(KAIST 26-01, Causal)`；`fig164(b)`：`Avatar Forcing\n(KAIST 26-01, ~500 ms)`）。
- **无空格 `AvatarForcing`**：Cui et al., **浙大/可灵（ZJU/Kling）**, `2026-03`（`arXiv:2603.14331`），1 步前瞻去噪 **`514.0 ms`** = `480 ms` 前瞻 + `34 ms` 去噪（`fig78(a)`：`AvatarForcing\n(浙大/可灵 26-03 · 单步)` / `AvatarForcing\n(ZJU/Kling 26-03, 1-Step)`；`fig164(b)`：`AvatarForcing\n(浙大/可灵 26-03, 514 ms)` / `AvatarForcing\n(ZJU/Kling 26-03, 514 ms)`）。
- **概念图 `fig136`（`scripts/concept_part4.py`）**：`Audio2Motion 动作头\nAvatar Forcing / AvatarForcing\n25–30 fps 动作潜态` / `Audio2Motion Head\nAvatar Forcing / AvatarForcing\n25–30 fps latents`。

### 1.4 6 幅首页与双工架构 SVG 可读性升级对比（`ISS-P1-19` / `ISS-P2-12`）

| 指标维度 | 升级前基线 | Phase 1B 升级后实测 | 达标状态 |
|---|---|---|---|
| `course-cover{,-still}{,-en}.svg` 画布 `viewBox` | `960 × 486` | **`980 × 520`** | 纵向与卡片留白显著扩容，零框体溢出 |
| `duplex-compare{,-en}.svg` 画布 `viewBox` | `920 × 320` | **`980 × 376`** | 时序轨与标题完整解耦，竖向辅助虚线分段避让标题 |
| `<text>` 最小字号 | `7.0 px`（含 81 处 `< 9.0 px`） | **`9.6 px`**（`0` 处 `< 9.6 px`） | 彻底消除微缩不可读字号 |
| `<text>` `>= 10.0 px` 占比 | `< 45%` | **`85.1%`（封面）/ `95.0%`（双工）** | 主体字号全面跃升至 `10.0–22.0 px` |
| `<tspan>` 公式上下标最小字号 | `6.5 px` | **`8.4 px`** | 上下标清晰可读，`<style>` 零 CSS 字号覆盖 |
| `-en.svg` CJK/全角残留 & 全量 `\u2225` (`∥`) | `0` / `0` | **`0` / `0`** | 通过 `generate_readme_svgs.py --check` 与 `figure_evidence.py` |

---

## 二、Wave 1（10/10 路并行设计子代理）与 Wave 2（10/10 路独立交叉只读复核子代理）全记录

### 2.1 Wave 1：10/10 并行设计槽位记录（全部完成）

| 槽位 | 角色职责 | 子代理会话 ID | 状态 |
|---|---|---|---|
| `W1-S01` | `quant_style.py` & `audit_figure_layout.py` 跨平台 `PingFang.ttc` 幂等注册设计 | `c_af0952fcfe5cd625` | 已完成 |
| `W1-S02` | `make_quant_part1.py` 前半（`fig00..24`）版式修复与 5 幅仿真标识设计 | `c_f14f43c2e279d732` | 已完成 |
| `W1-S03` | `make_quant_part1.py` 后半（`fig25..44`）版式修复与 3 幅仿真标识设计 | `c_626c5e7197903b2a` | 已完成 |
| `W1-S04` | `make_quant_part2.py` 前段（`fig45..64`）版式修复与 3 幅仿真标识设计 | `c_642c06897ba64bea` | 已完成 |
| `W1-S05` | `make_quant_part2.py` 中段（`fig65..77, 79..87`）版式修复与 9 幅仿真标识设计 | `c_a0c1fd32092d8558` | 已完成 |
| `W1-S06` | `make_quant_part2.py` `fig78`/`fig164` `Avatar Forcing` 消歧与 `fig160..163` 标识设计 | `c_280b97a036d0db68` | 已完成 |
| `W1-S07` | `concept_part{1,2}.py` `fig93` `$S \cup M \cup E$` 公式化与双字体框体裕度核查 | `c_8584ff2319ba2390` | 已完成 |
| `W1-S08` | `concept_part{3,4,5}.py` `fig132` 双语公式拥挤修复与多面板框体核查 | `c_ad1d404065fd70e5` | 已完成 |
| `W1-S09` | `generate_readme_svgs.py` 6 幅首页与双工 SVG 字体与几何重构设计 | `c_80ce673de28d5351` | 已完成 |
| `W1-S10` | `tests/test_phase1b_regressions.py` 四维回归单测与技能/说明文档同步方案 | `c_fd5194f94b9125ea` | 已完成 |

### 2.2 Wave 2：10/10 独立交叉只读复核发现与主控架构师返工闭环（收敛至 `0 P0 / 0 P1`）

| 复核槽位 | 独立只读审查范围 | 子代理会话 ID | 初始分级发现 | 主控架构师返工闭环动作（终验状态） |
|---|---|---|---|---|
| `W2-RT01` | `quant_style.py`, `audit_figure_layout.py` | `c_f997c4fd56552da3` | `0 P0, 1 P1, 2 P2` | 捕获 Matplotlib `<3.11` `FT2Font(..., face_index=...)` `TypeError` 并优雅回退 `addfont(resolved)`；改用 `callable(getattr(cache_fn, "cache_clear", None))`（**已闭环**） |
| `W2-RT02` | `make_quant_part1.py` 版面与 PNG 视觉复核 | `c_dcc1ea4d6c6edc71` | `0 P0, 2 P1, 1 P2` | `fig24(a)` `Qwen3.5-Omni-Flash` 改置 `(-32, -22)` 彻底避开绿点；`fig33(b)` `MiniMax` 改置蓝三角正下方 `(-4, -15)` `ha="center"` 避开蓝三角与邻点；`fig25(b)` 绿框移至 `(18.2, 13.5)` 避开黄虚线（**已闭环并经多模态复核**） |
| `W2-RT03` | `make_quant_part1.py` 8 幅认识论标识 | `c_28edf7afef8d4caf` | `0 P0, 0 P1, 3 P2` | 确认 8 幅分面板定性精准、`fig00(a)` 未误标仿真、零内部审计代号（**已闭环**） |
| `W2-RT04` | `make_quant_part2.py` `fig45..64` 版面与标识 | `c_2a03bcf600bc0d9f` | `0 P0, 1 P1, 4 P2` | `fig50(b)` 左界拓宽至 `xlim(85, 1345)` 使英文 `"Native S2S p95"` 远离左轴脊线；`fig50(a)` 补齐对称标签 `（分段预算设定）`/`(Stage Budget)`；`fig61(a)` 收紧 `±0.11` 偏移（**已闭环并经多模态复核**） |
| `W2-RT05` | `make_quant_part2.py` `fig65..87` 版面与字号 | `c_a8aa324d1aa7cbc9` | `0 P0, 1 P1, 4 P2` | 将 `fig79(b)` 源码遗留 `fontsize=7.6` 全部显式提升至 `8.0`；微调 `fig65(a,b)` 文本框坐标增扩留白（**已闭环**） |
| `W2-RT06` | `make_quant_part2.py` 其余 13 幅认识论标识 | `c_eb96364a00e4d9a1` | `0 P0, 0 P1, 2 P2` | 确认 `fig77(a)` AudioMarkBench 与 `(b)` Redwing 严格隔离；为 `fig74(b)` 增补对称标识 `（模型算例）`/`(Model Calc.)`（**已闭环**） |
| `W2-RT07` | `fig78`/`fig164` 对照第 18 章双论文消歧 | `c_2dc6e31af70ae527` | `0 P0, 0 P1, 3 P2` | `fig78` 与 `fig164` 双点数值与出处 100% 吻合第 18 章；同步升级 `concept_part4.py` `fig136` 为 `Avatar Forcing / AvatarForcing` 双命名（**已闭环**） |
| `W2-RT08` | `concept_part{1,4}.py` 与英文翻译词表 | `c_83c7d4b1eead08f1` | `0 P0, 0 P1, 3 P2` | 翻译词表 `exact` 键扩容至 `3,468` 条（新增 72 条、零删减、零 CJK 泄漏、零裸 `->`）（**已闭环**） |
| `W2-RT09` | 6 幅 README SVG 二维几何包络与无障碍 | `c_f4dc826da1920b35` | `0 P0, 1 P1, 2 P2` | 将 `duplex-compare{,-en}.svg` 在 `tx(0.85)` 处的竖向对齐虚线拆分为 `y=151..170` 与 `y=193..306` 两段，彻底避开 `y=186` 处的 Panel B 标题文字（**已闭环**） |
| `W2-RT10` | 回归测试突变咬合力、文档计数与 Git 边界 | `c_918654b4367f7ac8` | `0 P0, 3 P1, 2 P2` | 强化 `test_phase1b_regressions.py`（加入 `--strict-font-floor`、24 幅逐面板 `EXPECTED_PANEL_BADGES` 布尔真值表 + f-string 主标题校验、`fig78`/`fig164` `(label, latency_ms)` 精确 AST 绑定、`fig136` 双命名断言、SVG 内联 `style` 与 `<style>` 块 CSS 字号审计）；同步更新 `AGENTS{,_EN}.md` 与 `.agents/skills/*` 中全部 `3,468` / `668+` 计数（**已闭环**） |

---

## 三、修改与重生成文件总账（`529` 项变更，禁区路径 `0` 触碰）

1. **核心绘图、版式引擎与 SVG 生成脚本（8 个权威源文件）**：
   - `scripts/quant_style.py`
   - `scripts/audit_figure_layout.py`（仅接入 `register_system_cjk_fonts()`，全部审计门限零放宽）
   - `scripts/make_quant_part1.py`
   - `scripts/make_quant_part2.py`
   - `scripts/concept_part1.py`
   - `scripts/concept_part4.py`
   - `scripts/figure_en_translations.json`（`3,396 -> 3,468` `exact` 词条，`14` `figure_overrides`）
   - `scripts/generate_readme_svgs.py`
2. **新增回归单测与同步文档（9 个文件）**：
   - `tests/test_phase1b_regressions.py`（新增 4 大突变硬化回归测试）
   - `docs/figure-evidence.md`（同步全部 `#L<lineno>` 源码行号锚点）
   - `.agents/skills/omni-figure-pipeline/SKILL.md`
   - `.agents/skills/omni-exercises-and-kernels/SKILL.md`
   - `.agents/skills/omni-release-and-ci/SKILL.md`
   - `scripts/README.md`、`scripts/README_EN.md`
   - `AGENTS.md`、`AGENTS_EN.md`
   - `reports/carbon_revision_phase1b_report.md`（本报告）
3. **确定性重生成产物（511 个衍生文件）**：
   - `assets/readme/{course-cover,course-cover-still,course-cover-en,course-cover-still-en,duplex-compare,duplex-compare-en}.svg`（`6` 幅）
   - `figures/fig*.png`（`169` 幅）与 `figures_en/fig*.png`（`169` 幅，零 CJK 字符）
   - `codes/chapters/**/reports/figure*.json`（`99` 份，`metrics` 与 `HEAD` 比对 `0` 漂移）及 `reports/quant_part{1,2}_data.json`（`2` 份）
   - `site/**`（`33` 活页，`digest=19b19b264ba8`）与 `site_en/**`（`33` 活页，`digest=787cc55834ec`）
4. **严禁触碰路径零变更核验**：
   - `dist/omni-lm-tutorial.pdf`、`dist/omni-lm-tutorial-en.pdf`：**未触碰（`0` diff）**
   - `reports/carbon_revision_progress.md`、`tmp/`、`chapters/*.md`、`chapters_en/*.md`：**未触碰（`0` diff）**

---

## 四、终验 CLI 门禁实测退出码与 Phase 5 交接说明

| 核验门禁命令 | 退出码 | 实测关键指标摘要 |
|---|---:|---|
| `python3 scripts/audit_figure_layout.py --lang both --fail-on-error --strict-font-floor --strict-crowding` | **`0`** | **`SUMMARY: audited=[zh=169, en=169] errors=0 warnings=0 breakdown=[none]`** |
| `python3 scripts/portable_figure_report_checks.py` | **`0`** | `169/169` ZH PNG + `169/169` EN PNG + `99/99` JSON 报告（`729` 数值路径、`54` 预言机、`2,927` 项 SHA-256 摘要全绿） |
| `python3 scripts/figure_evidence.py` | **`0`** | `169 bilingual pairs, 99 reports, 6 SVGs`（`{'P': 157, 'RGB': 12}`，`docs/figure-evidence.md` 行号 100% 匹配） |
| `python3 scripts/generate_readme_svgs.py --check` | **`0`** | `OK: all 6 README SVGs verified byte-exact and structurally valid.` |
| `python3 scripts/style_lint.py --strict scripts/README.md` & `--en scripts/README_EN.md` | **`0`** | 中英 `HARD = 0`，软遥测告警均为 `0` |
| `python3 -m unittest -v tests/test_phase1b_regressions.py ...`（9 大核心图表/护栏/对抗/Phase 1A+1B 套件，121 项单测） | **`0`** | `Ran 121 tests in 42.791s — OK` |
| `python3 -m unittest discover -s tests`（全仓 68 个套件共 676 项单测） | `1`（仅沙盒软链边界） | **`672 / 672` 项可执行单测 `100% OK`（`failures = 0`）**；仅 4 项导入 `scripts/build_pdf_both.py` 的既有 PDF 测试因本会话沙盒禁止跨出工作区读取 `.venv/bin/python -> ~/miniforge3/bin/python` 符号链接报 `PermissionError`（非代码缺陷，宿主机 `.venv` 直跑全绿） |
| `python3 scripts/quality_check.py` / `quality_check_en.py` | `1`（预期 Phase 5 PDF 项） | 除 `PDF input source digest is stale`（各 **唯一 1 项**，因严格遵守“Phase 1B 禁重编 `dist/*.pdf`，留待 Phase 5”规则）外，全书章节、顶栏、公式、338 图、99 报告、6 实验室、251 锁表及 `site/` + `site_en/` **其余所有检查项 100% 通过** |
| `python3 scripts/run_portable_ci.py` | `1`（同上沙盒软链与预期 PDF 摘要） | 锚点、84 顶栏、双语 `style_lint --strict`（`HARD=0`）、课程导览页、6 幅 SVG、浏览器实验室、251 锁表、`relocate_evidence_lines --check`、证据/基准/双语/音频/习题核验、338 图/99 报告、全部 23 套章节与附录实验、18 套音频 `--check` **前置步骤全部 `OK`** |
| `git diff --check` | **`0`** | 零空白符错误、零冲突标记、零未跟踪垃圾文件 |

### Phase 5 合订本 PDF 重印交接备忘
- Phase 1B 已完成 `figures/*.png`、`figures_en/*.png`、`site/**` 与 `site_en/**` 的全量摘要刷新，按既定阶段纪律未重编 `dist/omni-lm-tutorial.pdf` 与 `dist/omni-lm-tutorial-en.pdf`。进入 Phase 5 终版收口时，执行 `.venv/bin/python scripts/build_pdf_both.py --build-date YYYY-MM-DD` 即可一次性刷新中英 PDF 的 `/SourceDigest` 与 `/HTMLInputSHA256` 并使 `quality_check{,_en}.py` 归零。

---

## 五、监工独立复验与条件验收附注（宿主环境，2026-12-20 09:04–09:21 CST）

> 本节由总负责人追加，证据来自宿主 `.venv` 独立复跑，不替代 Carbon 的 10+10 子代理记录，也不把“阶段范围通过”误称为“全仓发布门禁已全绿”。

- **基线与边界**：施工前 `HEAD=402e8a2`；Carbon 完成时未提交、未切分支。监工统计 `git status` 共 **529 项**（527 个跟踪文件修改 + 2 个未跟踪新文件：`tests/test_phase1b_regressions.py`、本报告）；`git diff --check` rc=0、`git diff --summary` 无权限变更；扫描 `dist/`、`tmp/`、`reports/carbon_revision_progress.md`、`chapters/`、`chapters_en/` 的差异为 **0**，教材正文、历史 PDF 与监工台账未被本任务改动。生成图不是手改：修改的是 `quant_style.py`、`audit_figure_layout.py`、`make_quant_part{1,2}.py`、`concept_part{1,4}.py`、`figure_en_translations.json`、`generate_readme_svgs.py` 等权威源，再重生成受影响的 PNG/JSON/SVG/站点与文档。
- **独立图面审计**：宿主执行 `.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error --strict-font-floor --strict-crowding`，**rc=0，audited=[zh=169, en=169]，errors=0 warnings=0**。这同时复核了 Carbon 初次重生成后与红队返工后的两次结果；初版宿主基线为 errors=34 warnings=8。
- **独立溯源与联动**：`portable_figure_report_checks.py` **rc=0**：169+169 PNG、99 JSON、729 数值路径、54 领域预言机、2,927 live SHA-256；`figure_evidence.py` **rc=0**（169 对、99 报告、6 SVG，中英 PNG 模式 `P:157 / RGB:12`）；`generate_readme_svgs.py --check` **rc=0**（6 幅 SVG byte-exact 且结构有效）。
- **独立回归**：红队强化后我先复跑新版 `tests.test_phase1b_regressions`，最终 **4/4 OK**（含 24 幅图逐面板布尔真值、双语副标题/f-string 翻译完整性、字体/审计抽查、fig78/fig164 双论文绑定与 fig136 消歧、SVG 字号下界等）。Phase 1A+1B 两套同时复跑 `Ran 16 tests ... OK`，rc=0。此前中间态一度出现 **16 个双语徽章翻译子用例失败**；Carbon 修正生成器/翻译契约后已消失，监工未放宽断言或删测试。Carbon 沙箱因软链边界只跑 672/676；**监工宿主实际全量复跑 `Ran 680 tests in 73.003s — OK`，rc=0**，含被沙箱跳过的 4 项 PDF 边界测试，故宿主口径以 680 项全过为准。
- **全量 CI 状态**：监工未把 Phase 1B 验收写成全仓 CI 通过。`run_portable_ci.py` 的最终发布门禁仍会因 `dist/*.pdf` 的 `/SourceDigest` 对应 Phase 1A/1B 源码、图与站点变化而过期失败；这是已登记留待 Phase 5 重印的同一唯一发布阻塞，不属于 Phase 1B 图表范围。Carbon 报告非 PDF 检查项全通过；最终封版前必须在 Phase 5 真实重印双语 PDF 并从宿主复跑全量 CI 至 rc=0。
- **验收结论**：Phase 1B 的图面错误/告警清零、24 幅仿真/示意徽章、同名 Avatar Forcing 双点消歧、封面/双工 SVG 字号与可访问性、受影响图/JSON/站点全链路溯源、强化回归与文档技能同步已达到阶段验收条件。监工以此提交**Phase 1B 条件验收检查点**；Phase 2–5、PDF 重印、最终全绿发布与总目标完成仍待后续施工。
