# 第三方组件、公开数据与许可边界声明（THIRD_PARTY.md）

🌐 **简体中文** ｜ [English](THIRD_PARTY_EN.md)

本仓库原创代码、教学内核、脚本与测试采用 **MIT 许可证**（[`LICENSE`](../../../LICENSE)）；原创教材正文、研究手册与教学插图采用 **CC BY-NC-SA 4.0 许可证**（[`LICENSE-DOCS`](../../../LICENSE-DOCS)）。根目录概览声明见 [`THIRD_PARTY.md`](../../../THIRD_PARTY.md)。

所有随仓打包的第三方组件与后续引入的公开短语音锚点均严格保留其原始许可条款，绝不重新许可：

| 资产路径 | 来源项目 | 原始许可 | 备注与核验边界 |
|---|---|---|---|
| `scripts/vendor/mathjax-3.2.2/` | MathJax 3.2.2 SVG + WOFF 字体 | **Apache-2.0** | 保留原始 `LICENSE` 文本；`build_pdf.py` 对 7 个活跃 SVG/SRE/度量字体文件逐字节核验 SHA-256，对 `LICENSE` 与 22 个旧版 WOFF 字体做存在性与非空校验 |
| `scripts/vendor/mathjax-3.2.2/a11y/sre.js` 与 `sre/mathmaps/` | Speech Rule Engine (SRE) 4.0.6 | **Apache-2.0** | 保留原始 `SRE-LICENSE`；提供合订本 PDF 公式英文无障碍朗读说明 |
| `assets/audio/real_voice/`（9 段 `rv_00{1..3}_{20,50,80}.wav` 与 `MANIFEST.json`） | Internet Archive LibriVox `sestinas_1808_librivox` | **Public Domain Mark 1.0** | 9 段 2.4 秒 16 kHz 单声道真人朗读切片（约 0.66 MiB），随仓提供独立溯源清单与 SHA-256 核验 |
| `codes/chapters/ch00/SOURCES.lock.json`（v2.1）登记的 268 个上游项目 | 各自官方 GitHub / Hugging Face 组织（覆盖 Cat 1–Cat 9，含第 17 章 4 个离散扩散仓库 `C2-44`–`C2-47`） | 按条目分栏列明（代码许可 × 权重许可 × 数据/依赖备注） | 268 仓全部锁定实测 40 位提交 SHA、0 仓 `unverified_upstream`，按五级许可门禁由 [`upstream/fetch_upstreams.py`](upstream/fetch_upstreams.py) 按需稀疏拉取且不随仓打包源码或权重：默认允许 `permissive` 197 仓 + `weak_copyleft` 4 仓 = 201 仓，显式授权隔离 `strong_copyleft` 2 仓 + `non_commercial_research` 65 仓 = 67 仓；其中 `strong_copyleft` 含 `C9-08 Plachtaa/seed-vc`（GPL-3.0）与 `C4-07 unslothai/unsloth`（AGPL-3.0 Studio/CLI），须传 `--allow-copyleft`，非商研究仓须传 `--allow-non-commercial`；自动注入 `GIT_LFS_SKIP_SMUDGE=1` 与 42 条二进制稀疏排除规则；商业使用前请逐层核对 `L01`–`L25` 代码、权重、训练语料及内嵌依赖许可 |
| 规划中 16 段真实短音频锚点（随第 15 章 `§15.1.2` 与 HB-05 规范定义） | 仅限 CC0 或 CC-BY-4.0 公开语料 2～4 秒摘录 | **CC0 / CC-BY-4.0** | 引入时必须同步登记原始文件 URL、SHA-256、裁剪起止秒数与完整署名 |
