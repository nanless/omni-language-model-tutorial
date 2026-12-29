# 九卷精装 PDF 阅读验收记录（v3.0.0）

[English](pdf-reading-check-en.md)

## 怎样按需下载与校验 18 册正式 PDF/UA-1

自 `v3.0.0` 起，全书由 2.0 三卷扩展为 **九卷精装双语 PDF/UA-1（`Vol.0`–`Vol.8`，中英文各 9 卷，共 18 册）**。18 册二进制成品通过 GitHub Releases `v3.0.0` 不可变标签分发，仓库内以单一权威清单 [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json) 锚定全部 18 册的页数、字节数、`/SourceDigest`、HTML 输入摘要与 `SHA-256`（不再在 Git 仓库中提交大体积二进制 PDF）。

在仓库根目录执行以下命令完成本地清单自检、远端发布校验或按需下载：

```bash
# Guard N-06：离线校验 dist/PDF_MANIFEST.json 结构与 18 册元数据完整性
.venv/bin/python scripts/download_pdfs.py --check-manifest

# 远端验收：核验 GitHub Releases v3.0.0 全部 18 个不可变 URL 可达且字节与清单一致
.venv/bin/python scripts/download_pdfs.py --verify-remote --lang both

# 按需下载并自动校验 SHA-256（--lang 可选 zh / en / both；--volume 可选 vol0..vol8）
.venv/bin/python scripts/download_pdfs.py --lang zh --volume vol0
```

## 怎样复查两次构建

保留同一语种、同一分卷的两份正式 PDF，分别存为 `original.pdf` 和 `rebuilt.pdf`。若要定位不可复现的字节，先固定源码、构建日期、依赖、浏览器与字体版本，在两个干净目录构建。把两份文件和下列命令输出的 JSON 一起归档。只有大小差、原件摘要与页面截图时，无法事后找回第一个不同的对象。

```bash
.venv/bin/python scripts/compare_pdf_editions.py original.pdf rebuilt.pdf > comparison.json
.venv/bin/python -m unittest tests.test_pdf_comparison
```

先看 `byte_equal`。文件完全相同时省去重复解析。文件不同时，`first_byte_difference` 是从 0 开始的字节偏移，`physical_details` 按交叉引用表寻找两侧对象。若差异位于两个对象流内，`packed_member_difference` 可进一步指向解压后首个不同的成员。对象号只用于定位文件内的存储位置。

再看 `checked_semantics_equal` 和 `semantic_difference`。例如，`page/2/annotation/0` 是第 2 页第一条注释，`tags/K/0` 是结构树根节点的首个子项。工具比较书签与链接落点、结构树及反向关联、朗读文字、页面尺度、绘制流、字体程序及映射、图像和嵌套图形资源。它会报告首个不同的记录。只要两个文件的记录均成功读取且匹配，默认退出码就是 0。若存储方式也必须相同，在比较命令中加 `--require-byte-equal`。

工具面向本项目导出的 PDF。记录一致不证明所有元数据、视觉效果或读屏表现一致。发布时仍需运行双语质量检查（`scripts/quality_check.py --pdf-mode release-manifest` 与 `scripts/quality_check_en.py --pdf-mode release-manifest`）。

## 当前 v3.0.0 九卷精装双语 PDF/UA-1 实测清单（18 册）

本套九卷精装出版物信息截止与建档日期均为 `2026-12-25`，全部 18 册由 `scripts/build_pdf.py`（中文）与 `scripts/build_pdf_en.py`（英文）并行编译，均符合 PDF/UA-1 结构标签、`min_CTM >= 0.7500`、零康熙部首损坏（`U+2E80–U+2FDF`）与零孤立断行门禁。完整 64 位 SHA-256 与构建元数据以 [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json) 为唯一权威源：

- **中文 9 卷合计**：**`1,839` 页** · **`96.72 MiB`**（`101,416,365 B`）
- **英文 9 卷合计**：**`1,990` 页** · **`81.31 MiB`**（`85,261,965 B`）
- **双语 18 册总计**：**`3,829` 页** · **`178.03 MiB`**（`186,678,330 B`）

| 分卷 ID | 语种与分卷内容 | 页数 | 体积（`MiB` / 字节） | `source_digest` | `sha256`（前 12 位） | GitHub Releases `v3.0.0` 不可变地址 |
|---|---|---:|---:|---|---|---|
| `zh-vol0` | 中文导引卷（`Vol.0`：声音、频谱与语音大模型入门） | **46** | `3.86 MiB`（`4,048,130 B`） | `003ea9d868e5` | `608e9d0dbbf9` | [`omni-lm-tutorial-vol0.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol0.pdf) |
| `en-vol0` | 英文导引卷（`Vol.0`：Getting Started） | **48** | `2.98 MiB`（`3,127,069 B`） | `51cb7e90bfa1` | `64d477b8c9d8` | [`omni-lm-tutorial-en-vol0.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol0.pdf) |
| `zh-vol1` | 中文卷一（`Vol.1`：声学基础、前端、SSL、ASR 与多说话人） | **262** | `13.27 MiB`（`13,918,701 B`） | `b80d1abf54af` | `329743e981e7` | [`omni-lm-tutorial-vol1.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol1.pdf) |
| `en-vol1` | 英文卷一（`Vol.1`：Perception & ASR） | **269** | `11.26 MiB`（`11,811,758 B`） | `81f641e32653` | `e08e3efa505e` | [`omni-lm-tutorial-en-vol1.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol1.pdf) |
| `zh-vol2` | 中文卷二（`Vol.2`：通用音频理解、副语言、主干与可解释性） | **211** | `12.28 MiB`（`12,877,119 B`） | `aec75e0d2b8f` | `f1d1684c5fac` | [`omni-lm-tutorial-vol2.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol2.pdf) |
| `en-vol2` | 英文卷二（`Vol.2`：Thinker Brain & Interpretability） | **223** | `10.39 MiB`（`10,896,543 B`） | `145df98473e5` | `4888e06fe236` | [`omni-lm-tutorial-en-vol2.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol2.pdf) |
| `zh-vol3` | 中文卷三（`Vol.3`：流式语音输出、全双工、Voice Agent 与服务） | **197** | `13.60 MiB`（`14,264,689 B`） | `750603d6734d` | `ce1b2d5e2857` | [`omni-lm-tutorial-vol3.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol3.pdf) |
| `en-vol3` | 英文卷三（`Vol.3`：Duplex, Voice Agents & Serving） | **214** | `11.57 MiB`（`12,128,450 B`） | `41864315e1db` | `98f4425d4dfa` | [`omni-lm-tutorial-en-vol3.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol3.pdf) |
| `zh-vol4` | 中文卷四（`Vol.4`：多模态预训练、微调、在线 RL 与音频安全） | **172** | `10.22 MiB`（`10,716,163 B`） | `ccdd3e79cbea` | `173af34a3df3` | [`omni-lm-tutorial-vol4.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol4.pdf) |
| `en-vol4` | 英文卷四（`Vol.4`：Pretraining, SFT, Online RL & Safety） | **184** | `8.29 MiB`（`8,690,361 B`） | `0b0544996b56` | `7d525db476b4` | [`omni-lm-tutorial-en-vol4.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol4.pdf) |
| `zh-vol5` | 中文卷五（`Vol.5`：语料体系、评测基准与多模型难例剖析） | **194** | `11.56 MiB`（`12,123,931 B`） | `b2b855f98010` | `4395c38980de` | [`omni-lm-tutorial-vol5.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol5.pdf) |
| `en-vol5` | 英文卷五（`Vol.5`：Corpora, Benchmarks & Case Studies） | **208** | `9.54 MiB`（`10,000,058 B`） | `92d38b642ebc` | `60972908a35b` | [`omni-lm-tutorial-en-vol5.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol5.pdf) |
| `zh-vol6` | 中文卷六（`Vol.6`：选修——声学生成、音乐分离与空间具身） | **101** | `9.21 MiB`（`9,659,211 B`） | `018df983316f` | `744db55847e2` | [`omni-lm-tutorial-vol6.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol6.pdf) |
| `en-vol6` | 英文卷六（`Vol.6`：Electives: Generation, Music & Spatial） | **114** | `7.60 MiB`（`7,974,146 B`） | `cc54815ff262` | `5a64519db6fa` | [`omni-lm-tutorial-en-vol6.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol6.pdf) |
| `zh-vol7` | 中文卷七（`Vol.7`：38 册独立题解、16 道 CAP 与附录 A–C） | **474** | `14.93 MiB`（`15,656,510 B`） | `b14fe4684287` | `fdc70e16b2a7` | [`omni-lm-tutorial-vol7.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol7.pdf) |
| `en-vol7` | 英文卷七（`Vol.7`：Workbooks, Capstones & Appendices） | **537** | `14.09 MiB`（`14,777,876 B`） | `772ab33ac0c1` | `823efca53c3e` | [`omni-lm-tutorial-en-vol7.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol7.pdf) |
| `zh-vol8` | 中文卷八（`Vol.8`：源码解析手册 `HB-00`–`HB-07` 与 5 座实战营） | **182** | `7.77 MiB`（`8,151,911 B`） | `5f39da238e6c` | `8978dcb81edd` | [`omni-lm-tutorial-vol8.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-vol8.pdf) |
| `en-vol8` | 英文卷八（`Vol.8`：Source Handbooks & Workshops） | **193** | `5.58 MiB`（`5,855,704 B`） | `9e5e8d6bef4c` | `a4c0d4841363` | [`omni-lm-tutorial-en-vol8.pdf`](https://github.com/nanless/omni-language-model-tutorial/releases/download/v3.0.0/omni-lm-tutorial-en-vol8.pdf) |

## v3.0.0 物理抽查页码与 150 DPI 视觉目检记录（Wave 10 R2）

以下抽查针对当前 `v3.0.0` 九卷精装正式版（建档日期 `2026-12-25`，按每册封面为第 `1` 页计数），实测渲染 **150 DPI PNG** 并逐页亲眼核查 **10 个代表物理页**（覆盖封面、多列宽表、密集公式推导、双语 SVG/PNG 插图与厚卷尾页）。转图目检只覆盖静态版面，真人读屏、无障碍重排和实体打印在未实际执行前均保持“未验证”。

| 分卷与物理页码 | 抽查版面要素 | 150 DPI 视觉目检 | 真人读屏 / 实体打印 |
|---|---|---|---|
| `zh-vol2` `p.78` | 中文卷二密集推导与公式/表格排版 | 零裁切、零压字、零乱码（已目检通过） | 未验证 |
| `zh-vol2` `p.88` | 中文卷二插图、图注与跨栏版心边界 | 零裁切、零压字、零乱码（已目检通过） | 未验证 |
| `zh-vol3` `p.24` | 中文卷三编解码与流式结构图排版 | 零裁切、零压字、零乱码（已目检通过） | 未验证 |
| `zh-vol3` `p.69` | 中文卷三全双工时序表与公式编号 | 零裁切、零压字、零乱码（已目检通过） | 未验证 |
| `zh-vol6` `p.12` | 中文卷六选修卷公式与生成模型图面 | 零裁切、零压字、零乱码（已目检通过） | 未验证 |
| `zh-vol8` `p.4` | 中文卷八目录深度控制与手册起页 | 零裁切、零压字、零乱码（已目检通过） | 未验证 |
| `zh-vol8` `p.145` | 中文卷八源码与长代码块自动折行 | 零裁切、零压字、零乱码（已目检通过） | 未验证 |
| `en-vol1` `p.1` | 英文卷一封面版式与字体渲染 | 零裁切、零压字、零乱码（已目检通过） | 未验证 |
| `en-vol1` `p.164` | 英文卷一中段双语公式与图面混排 | 零裁切、零压字、零乱码（已目检通过） | 未验证 |
| `zh-vol7` `p.444` | 中文卷七厚卷附录与题解尾段版面 | 零裁切、零压字、零乱码（已目检通过） | 未验证 |

上述 10 页均已渲染为 150 DPI PNG 并逐页目检通过，未发现版面裁切、相邻行压字、SVG 损坏、孤立断行或 CJK/康熙部首（`U+2E80–U+2FDF`）字形损坏。全套 18 册的 `min_CTM`、PDF/UA-1 标签完整度与书签/内链自洽性由构建门禁与 `quality_check{,_en}.py --pdf-mode release-manifest` 统计得出，不来自这 10 页目检。其余页面以构建门禁与自动审计为准，未逐页目检。

> **历史归档（v2.0 三卷基线）**：早期 2.0 三卷精装版（中文 `1,002` 页 / `48.61 MiB`、英文 `1,056` 页 / `41.23 MiB`）的 6 页物理抽查（`zh-vol1` p.21/p.22/p.219、`en-vol1` p.238/p.321、`en-vol2` p.20，均目检通过）已随 v3.0.0 九卷拆分归档，旧版 `dist/omni-lm-tutorial*.pdf` 不再保留于源码仓库。

## `<pre>` 块超宽处理与折行审计

`<pre>` 块（代码、对齐的 ASCII 图、分隔线）超出 A4 版心宽度时，构建脚本先自动缩小字号，下限 `9 px`；缩到下限仍放不下的行，按 `pre-wrap` 折行。折行可能把一条分隔线断成两段，因此使用 `scripts/pdf_wrap_audit.py` 只读扫描已编译 PDF，找出“满宽分隔线下方多出一段只含分隔字符的碎片行”，并逐页列出可疑页码。该脚本只检测这一类折断，不覆盖其他排版问题。

```bash
.venv/bin/python scripts/pdf_wrap_audit.py
```

## 已知边界说明

- **静态视觉检查与真人读屏边界**：文件比对与 150 DPI 转图目检无法替代真实屏幕阅读器朗读、无障碍重排及实体纸本印刷抽查。每次发布若出现排版或朗读失败项，均须保留分卷 ID、物理页码、现象、复现输入与修复后的复测结果。
- **行内公式右缘贴近版心**：少数含长行内公式的段落右端视觉上贴近版心边缘，后续应以提取 PDF 实际文字边界框的自动化几何方法做精确判定，不凭肉眼将未测页断言为“全册零右溢”。
