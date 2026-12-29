# 安全策略 · Security Policy

[English](#english)

## 受支持的版本

本仓库为静态教材、零 GPU 教学代码核与离线课程站项目，安全修复仅针对以下版本提供：

| 版本 / 分支 | 是否提供安全维护 |
|---|---|
| `main` 分支最新修订 | 支持 |
| 最近一期 GitHub Release 发行版 | 支持 |
| 更早的归档版本或分支 | 不再维护，请更新至 `main` |

## 适用范围与排除项

**属于本策略受理范围的问题：**

- 静态课程站（`site/`、`site_en/`）、搜索索引（`site_search.py`）与 18 枚浏览器交互工具页面（14 枚活跃工具 + 4 枚融合重定向壳，`assets/readme/lab/`）中的跨站脚本（XSS）、恶意跳转或未预期外链请求；
- 本地预览服务（`scripts/serve_site.py`）中的路径遍历、符号链接逃逸、`Range` 请求异常或拒绝服务问题；
- 构建、校验、打包脚本（`scripts/`）或 GitHub Actions 工作流（`.github/workflows/`）中的命令注入、不安全文件写入与供应链风险；
- 随仓第三方静态依赖（如 `scripts/vendor/mathjax-3.2.2/`）或 `requirements.txt` 锁定包中的已知安全隐患。

**不属于本策略范围的问题（请改用公开 Issue 或对应上游渠道）：**

- 教材正文、公式推导、数字算例或翻译中的笔误与勘误（请提交内容勘误 Issue）；
- `codes/chapters/ch00/SOURCES.lock.json` 所索引的 278 个外部上游开源仓库自身的安全漏洞（请直接向对应上游项目上报）；
- 教材第 27–28 章中围绕语音水印、声纹隐私与模型安全的学术讨论或防御性示例；
- 需要攻击者已拥有本机完整代码写权限的前置场景。

## 私密上报方式

如发现上述范围内的安全隐患，请**不要**直接在公开 Issue 或 Pull Request 中披露复现细节，请通过 GitHub Security Advisories 私密提交：

- [创建 GitHub 私密安全通告（Security Advisory）](https://github.com/nanless/omni-language-model-tutorial/security/advisories/new)

提交时请尽量附带：

1. 受影响的文件路径、脚本或页面地址；
2. 最小复现步骤与输入样例；
3. 潜在影响评估（如能否在离线浏览器或本地服务中触发）及可行的修复思路（如有）。

维护者收到报告后会核实复现范围、在修复前保持信息私密，并在修复合入 `main` 后根据影响程度决定是否发布公开说明。

---

## English

### Supported Versions

Security fixes are maintained for the following revisions of this repository:

| Version / Branch | Supported |
|---|---|
| Latest `main` branch | Yes |
| Latest GitHub Release | Yes |
| Older snapshots or branches | No — please update to `main` |

### Scope and Exclusions

**In scope:**

- Cross-site scripting (XSS), unsafe HTML/script injection, or unexpected external network calls in the static course sites (`site/`, `site_en/`), offline search bundles (`site_search.py`), or the 18 interactive browser tool pages (14 active tools + 4 consolidated redirect shells, `assets/readme/lab/`).
- Path traversal, symlink escape, malformed `Range` handling, or denial-of-service issues in the local preview server (`scripts/serve_site.py`).
- Command injection, unsafe file writes, or supply-chain issues in build/verification scripts (`scripts/`) and GitHub Actions workflows (`.github/workflows/`).
- Known security vulnerabilities in vendored assets (such as `scripts/vendor/mathjax-3.2.2/`) or packages pinned in `requirements.txt`.

**Out of scope (please use public issues or upstream channels instead):**

- Content errata, mathematical typos, or translation mismatches in textbook chapters and handbooks (use the Content Errata issue form).
- Vulnerabilities inside the 278 external third-party repositories indexed in `codes/chapters/ch00/SOURCES.lock.json` (report directly to the respective upstream maintainers).
- Academic discussions or defensive examples of audio watermarking, speaker privacy, and model safety in Chapters 27–28.
- Scenarios requiring prior arbitrary local write access to the repository.

### Reporting a Vulnerability

Please **do not** disclose security vulnerabilities in public issues or pull requests. Submit a private report through GitHub Security Advisories:

- [Open a private GitHub Security Advisory](https://github.com/nanless/omni-language-model-tutorial/security/advisories/new)

Include as much of the following as possible:

1. Affected file path, script, or page URL.
2. Minimal reproduction steps and sample input.
3. Practical impact (for example, local server exposure or browser script execution) and any suggested fix.

The maintainer will verify the report privately, prepare a fix on `main`, and publish an advisory note once a fix is available when warranted.
