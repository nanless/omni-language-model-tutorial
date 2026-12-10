# 第三方组件、公开数据与许可边界声明（THIRD_PARTY.md）

🌐 **简体中文** ｜ [English](THIRD_PARTY_EN.md)

本仓库原创代码、教学内核、脚本与测试采用 **MIT 许可证**（[`LICENSE`](../../../LICENSE)）；原创教材正文、研究手册与教学插图采用 **CC BY-NC-SA 4.0 许可证**（[`LICENSE-DOCS`](../../../LICENSE-DOCS)）。

所有随仓打包的第三方组件与后续引入的公开短语音锚点均严格保留其原始许可条款，绝不重新许可：

| 资产路径 | 来源项目 | 原始许可 | 备注与核验边界 |
|---|---|---|---|
| `scripts/vendor/mathjax-3.2.2/` | MathJax 3.2.2 SVG + WOFF 字体 | **Apache-2.0** | 保留原始 `LICENSE` 文本；由 `build_pdf.py` 逐字节核验 SHA-256 |
| `scripts/vendor/mathjax-3.2.2/a11y/sre.js` 与 `sre/mathmaps/` | Speech Rule Engine (SRE) 4.0.6 | **Apache-2.0** | 保留原始 `SRE-LICENSE`；提供合订本 PDF 公式英文无障碍朗读说明 |
| `codes/chapters/ch00/SOURCES.lock.json`（v2.1）登记的 251 个上游项目 | 各自官方 GitHub / Hugging Face 组织（覆盖 Cat 1–Cat 9，含第 15 章 4 个离散扩散仓库 `C2-44`–`C2-47`） | 按条目分栏列明（代码许可 × 权重许可 × 数据/依赖备注） | 251 仓全部锁定实测 40 位提交 SHA、0 仓 `unverified_upstream`，按五级许可门禁（含 `strong_copyleft` 独立隔离 `Plachtaa/seed-vc` GPL-3.0）由 [`upstream/fetch_upstreams.py`](upstream/fetch_upstreams.py) 按需稀疏拉取且不随仓打包源码或权重；商业使用前请逐层核对 `L01`–`L25` 代码、权重、训练语料及内嵌依赖许可 |
| 规划中 16 段真实短音频锚点（随第 13 章规范定义） | 仅限 CC0 或 CC-BY-4.0 公开语料 2～4 秒摘录 | **CC0 / CC-BY-4.0** | 引入时必须同步登记原始文件 URL、SHA-256、裁剪起止秒数与完整署名 |
