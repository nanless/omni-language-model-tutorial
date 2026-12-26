# 参与贡献 · Contributing

欢迎勘误、公式/代码复核、链接修正与零 GPU 实验改进。提 Issue 时请注明文档路径、小节号或题号，以及复现命令和预期结果。

## 提交 PR 的基本规则

1. **只改源文件，不手改衍生产物**：编辑 `chapters/`、`chapters_en/`、`codes/`、`scripts/` 或 `docs/` 等源文档与脚本，请勿手动修改 `site/`、`site_en/`、`dist/*.pdf`、`figures/`、`figures_en/` 或 `assets/readme/course-intro*.html`；修改源文件后须用 `scripts/` 下的对应构建脚本重新生成衍生品。
2. **遵守单一事实源（SSOT）与双语同步**：章节清单、图号、工具索引与数字口径均遵循 [`AGENTS.md`](AGENTS.md) 与 [`scripts/book_manifest.json`](scripts/book_manifest.json)；改动正文或手册时请同步更新中英文配对文件。
3. **提交前在仓库根目录跑通便携 CI**：

```bash
.venv/bin/python scripts/run_portable_ci.py
```

代码贡献按 [MIT 许可证](LICENSE)发布，原创教材正文与教学插图按 [CC BY-NC-SA 4.0](LICENSE-DOCS) 发布。

---

## English

Errata reports, equation or code verifications, link fixes, and zero-GPU lab improvements are welcome. When opening an issue, include the file path, section or exercise ID, reproduction command, and expected result.

### Pull Request Checklist

1. **Edit sources only—never hand-edit generated artifacts**: Make changes in `chapters/`, `chapters_en/`, `codes/`, `scripts/`, or `docs/`, and rebuild `site/`, `site_en/`, `dist/*.pdf`, `figures/`, `figures_en/`, or `assets/readme/course-intro*.html` with the scripts under `scripts/`.
2. **Follow the SSOT and bilingual parity rules**: Keep chapters, handbooks, figures, and manifest counts aligned with [`AGENTS_EN.md`](AGENTS_EN.md) and [`scripts/book_manifest.json`](scripts/book_manifest.json), updating Chinese and English pairs together.
3. **Run the portable CI gate from the repository root before opening a PR**:

```bash
.venv/bin/python scripts/run_portable_ci.py
```

Code contributions are released under the [MIT License](LICENSE); original textbook prose and instructional figures are licensed under [CC BY-NC-SA 4.0](LICENSE-DOCS).
