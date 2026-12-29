## 改动摘要 / Summary

- 修改内容与原因 / What changed and why:
- 关联 Issue / Related issue: (e.g., Fixes #123)

## 涉及范围 / Scope

- [ ] 正文、题解、研究手册或生态看板（`chapters/`、`chapters_en/`、`exercises/`、`exercises_en/`、`codes/chapters/ch00/research{,_en}/`、`ecosystem/`）
- [ ] 零 GPU 代码核、微玩具、实战营或测试（`codes/`、`workshops/`、`tests/`）
- [ ] 制图、站点、PDF、SSOT 清单或校验脚本（`scripts/`、`schema/`、`assets/readme/lab/`）
- [ ] 配套文档、索引或治理文件（`docs/`、`README*.md`、`.github/`）

## 提交前门禁自查 / PR Gate Checklist

请对照 [`CONTRIBUTING.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/CONTRIBUTING.md) 完成以下三条必检项：

- [ ] **1. 只改源文件，不手改衍生产物**：所有修改均在源文档、脚本或代码核中完成；如改动影响 `site/`、`site_en/`、`dist/PDF_MANIFEST.json`、`figures/`、`figures_en/` 或 `assets/readme/course-intro*.html`，已通过 `scripts/` 下对应构建脚本重新生成。 / **Edited sources only (never hand-edited generated artifacts)** and rebuilt affected outputs with scripts under `scripts/`.
- [ ] **2. 遵守单一事实源（SSOT）与双语同步**：章节清单、图号、工具索引与数字口径与 [`AGENTS.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/AGENTS.md) / [`AGENTS_EN.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/AGENTS_EN.md) 及 [`scripts/book_manifest.json`](https://github.com/nanless/omni-language-model-tutorial/blob/main/scripts/book_manifest.json) 一致；中英文配对文档已同步更新。 / **Aligned with SSOT (`AGENTS*.md`, `scripts/book_manifest.json`) and kept ZH/EN pairs in sync.**
- [ ] **3. 已在仓库根目录跑通便携 CI 与实战营冒烟测试**： / **Passed the portable CI gate and workshop smoke tests from the repository root:**

```bash
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
.venv/bin/python scripts/omni_lab.py workshop smoke
```

## 许可确认 / License Confirmation

- [ ] 代码贡献按 [MIT 许可证](https://github.com/nanless/omni-language-model-tutorial/blob/main/LICENSE) 发布，原创教材正文与教学插图按 [CC BY-NC-SA 4.0](https://github.com/nanless/omni-language-model-tutorial/blob/main/LICENSE-DOCS) 发布。 / Code contributions are released under [MIT](https://github.com/nanless/omni-language-model-tutorial/blob/main/LICENSE); original prose and figures under [CC BY-NC-SA 4.0](https://github.com/nanless/omni-language-model-tutorial/blob/main/LICENSE-DOCS).
