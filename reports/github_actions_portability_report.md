# GitHub Actions 跨平台可移植性与 Pages 自动部署修复报告

- **基准分支与提交**：`main`（`HEAD = origin/main = 2dce94a`）
- **修复日期**：2026-12-20
- **工程目标**：在不修改任何已发布资产（`dist/*.pdf`、`site/`、`site_en/`、`figures/`、`figures_en/`、`chapters*/`）及生产构建/重定位脚本（避免任何 SHA-256 或 `/SourceDigest` 失效）的前提下，修复 GitHub Actions 三平台（`ubuntu-latest`、`macos-15`、`windows-latest`）CI 失败与 `Publish course to GitHub Pages` 部署阻断问题。

## 1. 远端失败根因定位

### 1.1 三平台共同失败：`tests/test_phase1b_regressions.py` 严格实时重绘布局审计依赖作者机 Canonical 字体栈

- **远端现象**（`Publish course to GitHub Pages` run `50623058032`、`CI Quality & Unit Tests` run `50623058044`）：
  - `TestPhase1BRegressions.test_cjk_font_discovery_idempotent_and_spot_layout_zero_defects` 前半段字体发现幂等与 `resolve_cjk_font() in qs.CJK_FONTS` 在三平台均通过，但随后无条件调用 `audit_figure_layout.py --lang both --fail-on-error --strict-font-floor --strict-crowding --only fig24,fig25,fig33,fig45,fig50,fig61,fig65,fig74,fig78,fig79,fig93,fig132,fig136,fig164` 返回 `rc = 1`。
- **源码级三平台根因**：
  1. **`ubuntu-latest`**：无系统 CJK 字体、无 `Helvetica Neue`、无窄体英文字体，回退至 `DejaVu Sans`，触发 `1,619` 条缺失中文字形 `FONT-WARN:ERROR`（总计 `errors=1664`）。
  2. **`windows-latest`**：无 `PingFang SC` 与 `Helvetica Neue`（`scripts/make_figures_en.py:50` 首选英文字体），中文回退至 `Microsoft YaHei`、英文回退至 `Arial`，导致 `FONT-WARN` 以及字重与字宽度量差异引发的 `BOX` / `TEXT` / `LEGEND` / `TICK` 像素级几何偏移（`errors=30`）。
  3. **`macos-15`（GitHub Runner 镜像 vs 本地宿主 Mac）**：macOS Sequoia 将 `PingFang.ttc` 移至按需下载目录 `/System/Library/AssetsV2/com_apple_MobileAsset_Font*/**/PingFang.ttc`。本地作者机已下载该 `MobileAsset`（且安装了 `/System/Library/Fonts/Supplemental/Arial Narrow.ttf` 供 `quant_style._PRINT_SANS` 打印字号保底使用），而 GitHub 无头 `macos-15` Runner 未预装按需 `PingFang.ttc`（或缺失窄体打印字体），导致 `register_system_cjk_fonts()` 返回空列表并回退至 `Hiragino Sans GB`（字重 `bold/700` 而非 `PingFang SC` 的 `600`，且字框宽度不同），在 2px 严格拥挤门禁下返回 `rc = 1`。

### 1.2 Windows 额外失败：`tests/test_relocate_evidence_lines.py` POSIX 文件权限位断言与无特权符号链接边界

- **远端现象**（`windows-latest`）：
  - `TestRelocateEvidenceLines.test_posix_permissions_preserved_and_traversal_or_symlink_escape_blocked` 在 `paper_path.chmod(0o644)` 后断言 `paper_path.stat().st_mode & 0o777 == 0o644`，实际得到 `438 != 420`（`0o666 != 0o644`）。
- **源码级根因**：
  - Windows NTFS / MSVCRT `chmod` 仅支持只读标志位切换（可写文件恒报告 `0o666 = 438`），不存在 POSIX group/other `0o644` 权限位语义。
  - 同时审查同函数后续第 699 行 `(root / CH01_ZH).symlink_to(outside_md)`：若在未开启开发者模式或无 `SeCreateSymbolicLinkPrivilege` 的普通 Windows 账户下运行，`symlink_to` 会抛出 `OSError`（`WinError 1314`），需在不削弱 POSIX 及特权 Windows Runner 真实符号链接逃逸检查的前提下做好无特权回退验证。

### 1.3 GitHub Pages 工作流触发路径缺口：`.github/workflows/pages.yml`

- `.github/workflows/pages.yml` 的 `build` 作业执行 `python scripts/run_portable_ci.py`（内含 `unittest discover -s tests -v`），但 `on.push.paths` 白名单此前未包含 `'tests/**'`。
- 由于 `'.github/workflows/pages.yml'` 本身已在 `origin/main` 现有 `on.push.paths` 白名单（第 7 行）内，在 `pages.yml` 中补入 `- 'tests/**'` 既补齐了测试变更的持续部署闭环，又确保监工将本次提交推送到 `main` 时 **GitHub Actions 会自动触发 `Publish course to GitHub Pages` 工作流并部署新版线上站点**（同时仍支持 `workflow_dispatch` 手动触发）。

## 2. 精确变更清单与测试边界设计

本次仅修改 2 个测试文件、1 个工作流配置，新增本报告，**零生产脚本改动、零已发布资产改动**：

1. **`tests/test_phase1b_regressions.py`**
   - 新增纯函数 `canonical_spot_audit_font_status(installed_faces=None, resolved_cjk=None) -> tuple[bool, str]`，显式校验实时重绘严格布局审计所需的 3 项作者机字体条件：
     1. 首选 CJK 字体解析为 `'PingFang SC'` 且已注册；
     2. 首选英文字体 `'Helvetica Neue'`（`make_figures_en.ENGLISH_SANS_FONTS[0]`）已安装；
     3. 至少安装一种窄体打印保底英文字体（`'Arial Narrow'` / `'Liberation Sans Narrow'` / `'Roboto Condensed'`，且 `quant_style._PRINT_SANS[0]` 命中）。
   - 拆出跨平台无条件执行的 `test_cjk_font_discovery_idempotent_across_platforms`（在 Ubuntu / macOS-15 / Windows 永不跳过，验证 `register_system_cjk_fonts()` 幂等、`ttflist` 长度稳定及 `resolve_cjk_font() in qs.CJK_FONTS`）。
   - 新增 `test_canonical_spot_audit_font_status_matrix`，在全平台用确定性夹具覆盖 Canonical Mac、Ubuntu（仅 `DejaVu Sans`）、Windows（`Microsoft YaHei` + `Arial`）、无 `PingFang.ttc` 的 `macos-15` Runner（`Hiragino Sans GB`）、缺失窄体打印字体共 5 类矩阵分支及 `SkipTest` 触发路径（确认非 Canonical 环境不误调 `afl.main`）。
   - 在 `test_cjk_font_discovery_idempotent_and_spot_layout_zero_defects` 中：本地 Canonical Mac 完整执行 14 幅双语图 `--strict-font-floor --strict-crowding --fail-on-error` 零缺陷审计（毫不放宽门禁）；非 Canonical Runner 通过 `self.skipTest(...)` 输出精确缺失字体原因，不吞错误。
2. **`tests/test_relocate_evidence_lines.py`**
   - 新增 `@unittest.skipUnless(os.name == "posix", ...)` 修饰的 `test_posix_permissions_preserved_on_apply_and_backup`，在 Linux 与 macOS 上专门锁定 `0o644` 与 `0o600` 原子写及 `.bak` 备份权限保持。
   - 在全平台运行的 `test_posix_permissions_preserved_and_traversal_or_symlink_escape_blocked` 中：POSIX 平台继续断言 `0o644`，非 POSIX（Windows）断言原子替换后文件保持可读写（`os.access(..., R_OK | W_OK)`）；全平台无条件验证 `/../escaped.bak`、`\\..\\escaped.bak`、`../outside_intro.md`、`chapters\\01_intro.md` 路径穿越拦截；真实符号链接逃逸在 POSIX 与具备符号链接权限的 Windows Runner 上完整执行，仅当 Windows 抛出 `WinError 1314` 时回退到受控 `Path.resolve` 越界模拟断言以继续验证 `_resolve_under_root` 拦截逻辑。
   - 新增 `test_windows_nt_mode_and_unprivileged_symlink_fallback_simulation`，在本地直接模拟非 POSIX 权限与 `WinError 1314` 分支并验证通过。
3. **`.github/workflows/pages.yml`**
   - 在 `on.push.paths` 末尾新增 `- 'tests/**'`（1 行），其余构建、打包、上传与部署步骤保持不变；`.github/workflows/ci.yml` 审查确认无需改动。

## 3. 本地实测证据与资产指纹核验

- **目标测试套件**：
  - `tests.test_phase1b_regressions`：**6/6 通过**（宿主 Mac 实际运行 `audited=[zh=14, en=14] errors=0 warnings=0 breakdown=[none]`，同时覆盖 5 组跨平台字体矩阵与 `SkipTest` 分支）。
  - `tests.test_relocate_evidence_lines`：**17/17 通过**（含 POSIX `0o644`/`0o600` 专项保持、跨平台正反斜杠穿越拦截及 Windows `WinError 1314` 模拟分支）。
- **全量便携式 CI（`scripts/run_portable_ci.py`）**：
  - 全套 **759 项单元测试全部通过**（`Ran 759 tests in 358.660s — OK`）。
  - `Browser Labs Check`（Node 6 实验室）、`Portable Figure & 99-Report Checks`（338 张双语 PNG + 99 份数值报告）、19 章实验 + 3 附录核验 + 18 音频清单、`Publication Quality Gate (ZH)`、`Publication Quality Gate (EN)` **全部 `rc = 0` 通过**（总耗时 `669.41s`）。
- **GitHub Pages 打包与发布记录预演**：
  - 在隔离临时目录实测 `scripts/stage_pages.py` 与 `scripts/release_record.py --create`：成功校验 **14,596 条本地链接** 并通过整包 SHA-256 清单一致性核验。
- **已发布双卷 PDF 指纹零变动**：
  - `dist/omni-lm-tutorial.pdf`：SHA-256 `e9a697844bc176443a73773202248f7df27f87834c18223e5133e32e777d5caf`（未改动）
  - `dist/omni-lm-tutorial-en.pdf`：SHA-256 `93ff9dae852c8bb997cfdfb35a8a872fc6612e7cdd97383e04fc7f88d29a8c96`（未改动）

## 4. 残余边界说明

- 无头 CI Runner（`ubuntu-latest`、`windows-latest`、未下载按需 `PingFang.ttc` 的 `macos-15`）不执行依赖作者机字形度量的 14 图 Matplotlib 实时重绘像素级拥挤审计（日志会以 `skipped` 明确打印缺失的 Canonical 字体名称），但所有跨平台门禁——包括 338 张入库双语 PNG 的尺寸/DPI/色彩模式/SHA-256 溯源校验（`portable_figure_report_checks.py`）、`audit_figure_layout` 几何算法的合成图形单测（`test_skills_and_layout_guards.py`）、6 张 README SVG 字号下限审计及双卷 PDF/UA-1 全量回归——均在三平台完整强制执行。
