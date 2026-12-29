# 参与贡献 · Contributing

[English](#english)

欢迎勘误、公式/代码复核、链接修正与零 GPU 实验改进。提 Issue 时请注明文档路径、小节号或题号，以及复现命令和预期结果。

## 提交 PR 的基本规则

1. **只改源文件，不手改衍生产物**：编辑 `chapters/`、`chapters_en/`、`exercises/`、`exercises_en/`、`codes/`（含 `codes/kernels/`、`codes/omni_mini/`、`codes/toys/`、`codes/recipes/`）、`workshops/`、`ecosystem/`、`scripts/`、`schema/` 或 `docs/` 等源文档与脚本。严禁直接手改以下衍生生成物——`site/`、`site_en/`、`site{,_en}/assets/{glossary,ecosystem,labs,architectures}_data.js`、`figures/`、`figures_en/`、`figures/svg/`、`figures_en/svg/`、`assets/audio/v2/{hero,scenes}/`、`assets/audio/v2/MANIFEST_V2.json`、`assets/audio/audio_peaks.json`、`assets/audio/real_bench/audio_peaks_opus.json`、`assets/readme/course-intro*.html`、`assets/readme/course-cover*.svg`、`assets/readme/duplex-compare*.svg`、`dist/PDF_MANIFEST.json` 与 18 册九卷 PDF；修改源文件后须用 `scripts/` 下的对应构建脚本重新生成。
2. **遵守单一事实源（SSOT）与双语同步**：章节清单、图号、工具索引与数字口径均遵循 [`AGENTS.md`](AGENTS.md)、[`scripts/book_manifest.json`](scripts/book_manifest.json) 与 [`schema/counts_ssot.json`](schema/counts_ssot.json)；改动正文、独立习题册、生态看板或手册时请同步更新中英文配对文件。核心学习环境仅需 `pip install -e .`（`numpy>=1.26`，Python `>=3.10`）；重绘插图、站点或运行完整出版门禁时安装 `pip install -e ".[publish]"`。
3. **提交前在仓库根目录跑通便携 CI 与实战营冒烟测试**（`run_portable_ci.py` 不会自动运行 `workshops/`；三档 Profile：`zh-dev` 用于中文快检，`ci-headless` 用于跨平台无头 CI，`full-release` 用于全量发布与浏览器/PDF 门禁）：

```bash
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
.venv/bin/python scripts/omni_lab.py workshop smoke
```

## 3.0 模块定向门禁速查表

改动局部模块时，除跑通全量便携 CI 外，可按修改范围先执行对应定向门禁：

| 改动模块 | 定向校验命令 | 说明 |
| :--- | :--- | :--- |
| 六大 Wave-0 零幻觉守卫（`N-01..N-06`） | `verify_arxiv_ids.py --check` + `sync_counts_ssot.py --check` + `audit_arithmetic_consistency.py --strict` + `audit_paper_figures.py --strict` + `audit_audio_real_bench.py` + `download_pdfs.py --check-manifest` | 依次校验 arXiv 白/黑名单（`N-01`）、全局计数与 `reports/` 21 文件锁（`N-02`）、算术闭合（`N-03`）、87 张论文原图（`N-04`）、120 段 Opus 真声（`N-05`）与 `dist/PDF_MANIFEST.json`（`N-06`） |
| 英文正文 / 手册 / 习题册 | `.venv/bin/python scripts/prose_lint_en.py --strict` + `style_lint.py --strict --en` | `prose_lint_en.py` 默认启用 `--strict-fragments` 并查全部 `chapters_en/*.md`（改英文手册或习题册时附 `--files <paths...>`；降级诊断传 `--no-strict-fragments`） |
| SSOT 与站点打包数据 | `.venv/bin/python scripts/sync_ssot_artifacts.py --check` + `site_data_bundle.py --check` | 核对 `schema/symbols_ssot.json`、`schema/glossary_ssot.json`、`schema/architectures_ssot.json`、`docs/beginner_qa.json` 与 `site{,_en}/assets/{glossary,ecosystem,labs,architectures}_data.js` 一致性 |
| 音频与 Audio Pack v2 / Real-Bench | `.venv/bin/python scripts/build_audio_pack_v2.py --check` + `audit_audio_v2.py` + `audit_audio_real_bench.py` | 校验 `assets/audio/v2/` 哈希、来源分层与声学门禁，以及 120 段 Real-Bench Opus 共享增益组 |
| 双语顶栏 | `.venv/bin/python scripts/language_bars.py --check` | 校验全仓 220 份（110 对）双语语言栏同步 |
| 章节与架构双语 SVG | `.venv/bin/python scripts/svg_kit/build_all.py --check` + `make_svgs_en.py --check` | 校验中英 145 对双语 SVG（98 对教学示意图 + 47 对原生架构图 `svg_arch_*.svg`）与译表一致、无手改漂移 |
| 发布与深链门禁 | `.venv/bin/python scripts/quality_check.py` + `quality_check_en.py` | 默认启用 `--strict-deep-links` 校验手册与生态工作台深链；远端清单验收可传 `--pdf-mode release-manifest`（降级诊断需显式传 `--no-strict-deep-links`） |

## 3.0 三大子系统贡献规范

- **微玩具（`codes/toys/`，共 18 套 `toy01..18`）**：单文件严格控制在 `< 120` 行内，仅依赖 Python 标准库与纯 NumPy（零 GPU、零重依赖）；直接加载随仓真实母源并按 `-18 dBFS` 共享导出增益输出对照 WAV，禁止逐文件峰值归一化。
- **五营零 GPU 实战营（`workshops/01..05/`，28 项冒烟测试：`6+5+5+6+6`）**：保持 `--mode cpu-offline` 零 GPU 可复跑与独立单测结构；任何改动都必须通过 `.venv/bin/python scripts/omni_lab.py workshop smoke` 与 `.venv/bin/python -m unittest discover -s workshops -v`。
- **九卷 18 册离线 PDF 构建与分发（GitHub Releases + `dist/PDF_MANIFEST.json`）**：全书 9 卷中 + 9 卷英共 18 册正式 PDF/UA-1 经 GitHub Releases 分发，并由 `dist/PDF_MANIFEST.json` 锚定页数、字节与 SHA-256；本地交互式正式构建一律采用独立双进程并行执行 `build_pdf.py --volume all --build-date <YYYY-MM-DD>` 与 `build_pdf_en.py --volume all --build-date <YYYY-MM-DD>`（各自经 `dist/.publication.lock` 原子提交）；`--fast` 仅限草稿预览、严禁用于正式发布；参与 PDF 编译的正文严禁硬编码当前 PDF 精确页数；发布后以 `download_pdfs.py --verify-remote --lang both` 复核远端资产。

代码贡献按 [MIT 许可证](LICENSE) 发布，原创教材正文与教学插图按 [CC BY-NC-SA 4.0](LICENSE-DOCS) 发布。

---

## English

Errata reports, equation or code verifications, link fixes, and zero-GPU lab improvements are welcome. When opening an issue, include the file path, section or exercise ID, reproduction command, and expected result.

### Pull Request Checklist

1. **Edit sources only—never hand-edit generated artifacts**: Make changes in `chapters/`, `chapters_en/`, `exercises/`, `exercises_en/`, `codes/` (including `codes/kernels/`, `codes/omni_mini/`, `codes/toys/`, and `codes/recipes/`), `workshops/`, `ecosystem/`, `scripts/`, `schema/`, or `docs/`. Never hand-edit derived outputs: `site/`, `site_en/`, `site{,_en}/assets/{glossary,ecosystem,labs,architectures}_data.js`, `figures/`, `figures_en/`, `figures/svg/`, `figures_en/svg/`, `assets/audio/v2/{hero,scenes}/`, `assets/audio/v2/MANIFEST_V2.json`, `assets/audio/audio_peaks.json`, `assets/audio/real_bench/audio_peaks_opus.json`, `assets/readme/course-intro*.html`, `assets/readme/course-cover*.svg`, `assets/readme/duplex-compare*.svg`, `dist/PDF_MANIFEST.json`, or the 18 compiled nine-volume PDFs; always rebuild them with the corresponding scripts under `scripts/`.
2. **Follow the SSOT and bilingual parity rules**: Keep chapters, standalone workbooks, handbooks, ecosystem boards, figures, and manifest counts aligned with [`AGENTS_EN.md`](AGENTS_EN.md), [`scripts/book_manifest.json`](scripts/book_manifest.json), and [`schema/counts_ssot.json`](schema/counts_ssot.json), updating Chinese and English pairs together. Core learning needs only `pip install -e .` (`numpy>=1.26`, Python `>=3.10`); install `pip install -e ".[publish]"` when rebuilding figures, sites, or running publication gates.
3. **Run the portable CI gate and workshop smoke checks from the repository root before opening a PR** (`run_portable_ci.py` does not invoke `workshops/` automatically; choose from three CI profiles: `zh-dev` for fast Chinese iteration, `ci-headless` for cross-platform headless CI, and `full-release` for complete release + browser/PDF gates):

```bash
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
.venv/bin/python scripts/omni_lab.py workshop smoke
```

### Edition 3.0 Targeted Gate Quick Reference

Run the matching targeted gates alongside portable CI whenever you touch these modules:

| Modified Area | Targeted Gate Commands | Notes |
| :--- | :--- | :--- |
| Six Wave-0 zero-hallucination guards (`N-01..N-06`) | `verify_arxiv_ids.py --check` + `sync_counts_ssot.py --check` + `audit_arithmetic_consistency.py --strict` + `audit_paper_figures.py --strict` + `audit_audio_real_bench.py` + `download_pdfs.py --check-manifest` | Enforces the arXiv allowlist/denylist (`N-01`), global counts and 21-file `reports/` lock (`N-02`), arithmetic closure (`N-03`), 87 paper figures (`N-04`), 120 real-bench Opus clips (`N-05`), and `dist/PDF_MANIFEST.json` (`N-06`) |
| English prose / handbooks / workbooks | `.venv/bin/python scripts/prose_lint_en.py --strict` + `style_lint.py --strict --en` | `prose_lint_en.py` enables `--strict-fragments` by default across `chapters_en/*.md` (pass `--files <paths...>` for workbooks/handbooks; `--no-strict-fragments` for diagnostics) |
| SSOT & bundled site data | `.venv/bin/python scripts/sync_ssot_artifacts.py --check` + `site_data_bundle.py --check` | Checks `schema/symbols_ssot.json`, `schema/glossary_ssot.json`, `schema/architectures_ssot.json`, `docs/beginner_qa.json`, and `site{,_en}/assets/{glossary,ecosystem,labs,architectures}_data.js` |
| Audio Pack v2 & Real-Bench Opus | `.venv/bin/python scripts/build_audio_pack_v2.py --check` + `audit_audio_v2.py` + `audit_audio_real_bench.py` | Verifies `assets/audio/v2/` hashes, provenance tiers, acoustic checks, and the 120-clip Real-Bench Opus shared-gain groups |
| Bilingual language bars | `.venv/bin/python scripts/language_bars.py --check` | Verifies all 220 bilingual language-bar docs (110 pairs) |
| Bilingual chapter & architecture SVGs | `.venv/bin/python scripts/svg_kit/build_all.py --check` + `make_svgs_en.py --check` | Verifies all 145 ZH/EN SVG pairs (98 pedagogical + 47 native architecture `svg_arch_*.svg`) and translation table sync |
| Release & deep-link gates | `.venv/bin/python scripts/quality_check.py` + `quality_check_en.py` | Both enable `--strict-deep-links` by default for handbook & ecosystem deep-link parity; pass `--pdf-mode release-manifest` for remote manifest verification (`--no-strict-deep-links` for diagnostics) |

### Edition 3.0 Subsystem Guidelines

- **Micro-toys (`codes/toys/`, 18 scripts `toy01..18`)**: Keep each toy in a single file under `< 120` lines using only Python stdlib + pure NumPy (zero GPU); load real bundled masters and export contrastive WAVs with a shared `-18 dBFS` gain (never per-file peak-normalize).
- **Five zero-GPU workshops (`workshops/01..05/`, 28 smoke tests: `6+5+5+6+6`)**: Keep every workshop runnable offline with `--mode cpu-offline` and unit-tested; verify changes with `.venv/bin/python scripts/omni_lab.py workshop smoke` and `.venv/bin/python -m unittest discover -s workshops -v`.
- **Nine-volume 18-PDF build & delivery (GitHub Releases + `dist/PDF_MANIFEST.json`)**: All 18 official tagged PDF/UA-1 volumes (9 ZH + 9 EN) are distributed via GitHub Releases and anchored by `dist/PDF_MANIFEST.json` (page counts, byte sizes, and SHA-256 digests). Local interactive release builds must run `build_pdf.py --volume all --build-date <YYYY-MM-DD>` and `build_pdf_en.py --volume all --build-date <YYYY-MM-DD>` as two independent parallel processes (committing atomically via `dist/.publication.lock`); `--fast` is draft-only and forbidden for releases; never hardcode exact current PDF page counts in PDF-compiled chapter prose; verify remote assets after release with `download_pdfs.py --verify-remote --lang both`.

Code contributions are released under the [MIT License](LICENSE); original textbook prose and instructional figures are licensed under [CC BY-NC-SA 4.0](LICENSE-DOCS).
