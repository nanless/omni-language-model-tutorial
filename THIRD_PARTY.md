# 第三方组件、公开数据与四层许可边界声明（THIRD_PARTY.md）

[English](#english)

本仓库采用双许可发布原创资产，并严格隔离随仓第三方组件与按需稀疏检出的上游开源项目：

- **原创代码、纯 NumPy 教学内核、构建脚本与测试套件**：采用 **MIT License**（见根目录 [`LICENSE`](LICENSE)）。
- **原创双语教材正文、研究手册与教学插图**：采用 **CC BY-NC-SA 4.0**（见根目录 [`LICENSE-DOCS`](LICENSE-DOCS)）。
- **上游清单与检出规范唯一事实来源（SSOT）**：完整双语第三方详表以 [`codes/chapters/ch00/THIRD_PARTY.md`](codes/chapters/ch00/THIRD_PARTY.md) 与 [`codes/chapters/ch00/THIRD_PARTY_EN.md`](codes/chapters/ch00/THIRD_PARTY_EN.md) 为准，按需稀疏检出与五级许可门禁规范以 [`codes/chapters/ch00/upstream/README.md`](codes/chapters/ch00/upstream/README.md) 与 [`codes/chapters/ch00/upstream/README_EN.md`](codes/chapters/ch00/upstream/README_EN.md) 为准。

## 1. 随仓打包的第三方运行时资产（保留原始许可证）

所有随仓分发的第三方静态资源均完整保留原始许可证与版权声明，绝不重新许可：

| 资产路径 | 上游项目与版本 | 原始许可证 | 用途与校验方式 |
|---|---|---|---|
| `scripts/vendor/mathjax-3.2.2/` | MathJax 3.2.2（SVG + WOFF 字体） | **Apache-2.0** | 离线站点与 PDF 数学公式排版；`scripts/build_pdf.py` 对 7 个活跃 SVG/SRE/度量字体文件逐字节校验 SHA-256，对原始 `LICENSE` 与 22 个旧版 WOFF 字体做存在性与非空校验 |
| `scripts/vendor/mathjax-3.2.2/a11y/sre.js`、`sre/mathmaps/` | Speech Rule Engine (SRE) 4.0.6 | **Apache-2.0** | PDF/UA-1 公式无障碍英文朗读语义树；保留原始 `SRE-LICENSE` |

## 1.1 随仓打包的公有领域真人语音切片（`assets/audio/real_voice/`）

本仓库附带 **9 条 2.4 秒的真人语音切片**（16 kHz 单声道，合计 693,690 字节，约 **0.66 MiB**），来源为 **LibriVox** 公有领域录音 `sestinas_1808_librivox`（Sestinas 诗集朗读），许可为 **Public Domain Mark 1.0**。

- 每条的原始文件、偏移秒数、SHA-256 与字节数见 [`assets/audio/real_voice/MANIFEST.json`](assets/audio/real_voice/MANIFEST.json)。
- 用途：为第 3/4/5/9/16 章提供**真实人声对照锚点**（合成共振峰在演示码率、识别、合成、VAD 轮次与安全水印时会过于干净）。
- 处理：仅做截取与响度归一化（`loudnorm I=-20`），未做任何内容修改；原始录音本身无版权限制，署名非强制但在此保留出处。

## 1.2 规划中的 16 段真实短音频锚点规范

随第 15 章（`§15.1.2`）与 `HB-05` 规范定义的 **16 段规划中真实短音频锚点**仅限选取 **CC0 或 CC-BY-4.0** 公开语料的 2～4 秒摘录；后续引入仓库时必须同步登记原始文件 URL、SHA-256、裁剪起止秒数与完整署名，且绝不重新许可。

## 2. 上游开源参考仓库锁表（`SOURCES.lock.json`，不随仓打包源码或权重）

[`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json)（`schema_version: 2.1`）跨九大技术分类（Cat 1–Cat 9）登记并锁定 **268 个**上游开源项目，包含第 17 章 4 个离散扩散仓库 `NKU-HLT/DIFFA`、`ML-GSAI/LLaDA`、`kuleshov-group/mdlm` 与 `kuleshov-group/bd3lms`：

- **100% 提交锚定与零随仓分发**：全部 268 个条目均锁定实测 40 位 Git 提交 SHA（0 仓 `unverified_upstream`），本仓库不随 Git 树打包任何第三方上游源码、预训练权重或训练语料。
- **四层合规审计与五级门禁**：按“代码许可 × 权重许可 × 训练语料遗传条款 × 内嵌第三方依赖”四层记录，由 [`codes/chapters/ch00/upstream/fetch_upstreams.py`](codes/chapters/ch00/upstream/fetch_upstreams.py) 执行五级门禁。默认仅允许稀疏拉取 `permissive`（197 仓）与 `weak_copyleft`（4 仓），合计 201 仓；默认拒绝 `strong_copyleft` 2 仓与 `non_commercial_research` 65 仓，合计 67 仓显式授权。其中 `strong_copyleft` 独立隔离 `C9-08 Plachtaa/seed-vc`（GPL-3.0）与 `C4-07 unslothai/unsloth`（AGPL-3.0 Studio/CLI），须显式传 `--allow-copyleft`，非商研究仓须显式传 `--allow-non-commercial`；检出时自动注入 `GIT_LFS_SKIP_SMUDGE=1` 与 42 条二进制排除规则。
- **商业化前置核查**：商业部署前请对照 [`codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md`](codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 中 `L01`–`L25` 条款逐层核验上游仓库根目录 `LICENSE`、模型卡权重协议与训练数据遗传限制。

## English

This repository publishes original assets under a dual license while isolating bundled third-party runtimes, public-domain voice clips, and opt-in upstream references.

- **Dual-License Split**: Original software, pure-NumPy kernels, build scripts, and tests use the **MIT License** ([`LICENSE`](LICENSE)). Original bilingual chapters, research handbooks, and instructional figures use **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS)).
- **Vendored MathJax 3.2.2 & SRE 4.0.6**: Offline equation rendering assets under `scripts/vendor/mathjax-3.2.2/` retain **Apache-2.0** (`LICENSE` and `SRE-LICENSE`), with SHA-256 verification on active SVG, SRE, and metric-font files.
- **Bundled Real Voice Clips**: Nine 2.4-second LibriVox excerpts in [`assets/audio/real_voice/`](assets/audio/real_voice/MANIFEST.json) (`0.66 MiB`) carry **Public Domain Mark 1.0**; 16 planned short real-speech anchors require CC0 or CC-BY-4.0 provenance.
- **268 Pinned Upstreams (5 License Tiers)**: [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) pins 268 repositories across 9 categories without bundling upstream code or weights in Git. [`fetch_upstreams.py`](codes/chapters/ch00/upstream/fetch_upstreams.py) permits 201 default repositories (197 `permissive`, 4 `weak_copyleft`) and gates 67 opt-in entries (2 `strong_copyleft` via `--allow-copyleft`, 65 `non_commercial_research` via `--allow-non-commercial`).
- **Canonical English Notices**: For full third-party details, sparse-checkout rules, and `L01`–`L25` four-layer commercial checks, see [`codes/chapters/ch00/THIRD_PARTY_EN.md`](codes/chapters/ch00/THIRD_PARTY_EN.md), [`codes/chapters/ch00/upstream/README_EN.md`](codes/chapters/ch00/upstream/README_EN.md), and [HB-06](codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).
