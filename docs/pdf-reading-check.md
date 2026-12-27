# 三卷精装 PDF 阅读验收记录

[English](pdf-reading-check-en.md)

## 怎样复查两次构建

保留同一语种、同一分卷的两份正式 PDF，分别存为 `original.pdf` 和 `rebuilt.pdf`。若要定位不可复现的字节，先固定源码、构建日期、依赖、浏览器与字体版本，在两个干净目录构建。把两份文件和下列命令输出的 JSON 一起归档。只有大小差、原件摘要与页面截图时，无法事后找回第一个不同的对象。

```bash
.venv/bin/python scripts/compare_pdf_editions.py original.pdf rebuilt.pdf > comparison.json
.venv/bin/python -m unittest tests.test_pdf_comparison
```

先看 `byte_equal`。文件完全相同时省去重复解析。文件不同时，`first_byte_difference` 是从 0 开始的字节偏移，`physical_details` 按交叉引用表寻找两侧对象。若差异位于两个对象流内，`packed_member_difference` 可进一步指向解压后首个不同的成员。对象号只用于定位文件内的存储位置。

再看 `checked_semantics_equal` 和 `semantic_difference`。例如，`page/2/annotation/0` 是第 2 页第一条注释，`tags/K/0` 是结构树根节点的首个子项。工具比较书签与链接落点、结构树及反向关联、朗读文字、页面尺度、绘制流、字体程序及映射、图像和嵌套图形资源。它会报告首个不同的记录。只要两个文件的记录均成功读取且匹配，默认退出码就是 0。若存储方式也必须相同，在比较命令中加 `--require-byte-equal`。

工具面向本项目导出的 PDF。记录一致不证明所有元数据、视觉效果或读屏表现一致。发布时仍需运行双语质量检查。

## 当前 2.0 三卷精装双语 PDF 基线（6 册 + 2 份默认兼容主册）

本套三卷精装出版物信息截止与构建日期均为 `2026-12-25`，共交付 **6 册分卷正式 PDF/UA**，并同步生成 **2 份默认兼容主册**（[`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf) 与 [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf)），与各自语种的卷一逐字节一致。

- **中文三卷合计**：**901 页** · `42.31 MiB` · `735` 书签 · `8,005` 个 `/Formula` 结构节点 · 全册 `min_CTM=0.7500`
- **英文三卷合计**：**936 页** · `36.79 MiB` · `735` 书签 · `8,170` 个 `/Formula` 结构节点 · 全册 `min_CTM=0.7500`

| 语种与分卷 | 文件路径 | 页数 | 体积 | 书签 | `/Formula` | `min_CTM` | `/SourceDigest` | SHA-256（当前已验基线） |
|---|---|---:|---:|---:|---:|---:|---|---|
| 中文卷一（同默认兼容主册 `dist/omni-lm-tutorial.pdf`） | [`dist/omni-lm-tutorial-vol1.pdf`](../dist/omni-lm-tutorial-vol1.pdf) | **406** | `24.65 MiB` | `427` | `3,517` | `0.7500` | `8f31fbb1773a` | `6daa816a6782656f89074d1dfef6514159e83cd8b2bbf21d513ff9c28ea49334` |
| 中文卷二（前沿与源码手册） | [`dist/omni-lm-tutorial-vol2.pdf`](../dist/omni-lm-tutorial-vol2.pdf) | **219** | `9.06 MiB` | `232` | `973` | `0.7500` | `ebe20f09134e` | `dcde48f82088b93189d8a036b3d7943bc6a604ba265c8d5344c4bcd8353dd2f8` |
| 中文卷三（习题与速查参考） | [`dist/omni-lm-tutorial-vol3.pdf`](../dist/omni-lm-tutorial-vol3.pdf) | **276** | `8.60 MiB` | `76` | `3,515` | `0.7500` | `69f19cc2e462` | `d51ed9d19cffc93c29ed798a6bbd7c83887028551612ccd21cafeee09b049761` |
| 英文卷一（同默认兼容主册 `dist/omni-lm-tutorial-en.pdf`） | [`dist/omni-lm-tutorial-en-vol1.pdf`](../dist/omni-lm-tutorial-en-vol1.pdf) | **438** | `21.75 MiB` | `427` | `3,733` | `0.7500` | `8822661013a4` | `1b1f4860a651e2aded090985ab599701f2392bc5d1f56a0273a480bf0c961c7f` |
| 英文卷二（Frontiers & Handbooks） | [`dist/omni-lm-tutorial-en-vol2.pdf`](../dist/omni-lm-tutorial-en-vol2.pdf) | **226** | `7.57 MiB` | `232` | `939` | `0.7500` | `2535b0166295` | `968cf3a8802316f84d9e34f9de8be3a59cee4fa4b05db1b2e41ec9c2ca55858d` |
| 英文卷三（Workbook & Reference） | [`dist/omni-lm-tutorial-en-vol3.pdf`](../dist/omni-lm-tutorial-en-vol3.pdf) | **272** | `7.47 MiB` | `76` | `3,498` | `0.7500` | `1f2945b4e603` | `3193f4191193fa6f7ec8031e5cc901e1a867e30d93f2c2eae29bf6492af97bab` |

> **指纹更新说明**：`/SourceDigest` 用于核对输入源，SHA-256 用于核对下载字节。源码调整后执行终编重出 6 册 PDF 时，以当前发布提交的实测指纹为准。

## 2.0 三卷物理抽查页码与目检记录

以下抽查以 `2026-12-25` 2.0 三卷精装版实际物理页码为准（每册封面计第 `1` 页）。每次重编请记录提交版本、构建日期、6 册文件散列、页数与体积、操作系统、浏览器、字体及读屏软件版本；先按 100% 阅读，再放大至 200% 核查。转图目检只覆盖静态版面，真人读屏、无障碍重排和实体打印在未实际执行前均保持“未验证”。

| 分卷与物理抽查页码 | 抽查内容与版面核对要点 | 视觉转图目检 | 真人读屏 / 打印 |
|---|---|---|---|
| 中文卷一 `p.1` / `p.2` | 封面层级与书名排版；第 `2` 页目录右侧对齐页码、虚线引导符与书签落点一致性 | 已目检通过 | 未验证 |
| 中文卷一 `p.114` / `p.200` / `p.355` | `p.114`（§4.1 ASR 范式演进正文与行内公式）、`p.200`（音频推理表格与双栏插图）、`p.355`（§14.4.1 少步流匹配蒸馏与公式）的上下标、表宽与图注无重叠裁切 | 已目检通过 | 未验证 |
| 中文卷二 `p.1` / `p.2` / `p.100` / `p.219` | 封面与第 `2` 页第 17 章目录入口；`p.100` 源码手册代码块与张量轴序对齐；`p.219` 终页段落收尾无孤行截断 | 已目检通过 | 未验证 |
| 中文卷三 `p.1` / `p.2` / `p.3` / `p.75` / `p.200` / `p.276` | 封面、`p.2` 附录目录与 `p.3` 23 册习题册总目录；`p.75`（`E02-01` 题干公式）与 `p.200`（解答数值收束）；`p.276` 终页红线评审宽表零横向溢出 | 已目检通过 | 未验证 |
| 英文卷一 `p.1` / `p.2` / `p.200` / `p.438` | Cover 与 Table of Contents 引导符对齐；`p.200`（A800/A100 `sm_80` 量化表与正文）；`p.438` 终页第 16 章收尾与验证命令无折断 | 已目检通过 | 未验证 |
| 英文卷二 `p.1` / `p.2` / `p.100` / `p.226` | Cover 与第 `2` 页 Part VI 目录；`p.100`（`SplitResidualVectorQuantizer.forward()` 源码导读）；`p.226` 终页收束与跨章回锚链接清晰 | 已目检通过 | 未验证 |
| 英文卷三 `p.1` / `p.2` / `p.3` / `p.5–6` / `p.150` / `p.272` | Cover、`p.2` Appendices TOC 与 `p.3` 23 Workbooks TOC；`p.5–6`（Appendix A 符号基准与 N9 张量轴序宽表）；`p.150`（习题概率向量解答）；`p.272` 终页四里程碑收尾 | 已目检通过 | 未验证 |

上述抽查样本均未发现相邻行重叠、全局缩尺异常（全册 `min_CTM=0.7500`）、SVG 损坏、表宽裁切或 CJK/康熙部首（`U+2E80–U+2FDF`）字形损坏。每个失败项均须保留页码、视觉或朗读现象、复现输入和修改后的复测结果。可在临时副本移走一个图像的替代文字或对换两条公式的朗读文本，确认即便肉眼画面不变也能检出。文件对比只检查选定结构和内容，不能替代真人读屏验收。
