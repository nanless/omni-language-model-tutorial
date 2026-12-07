# Third-Party Components, Public Data & License Boundaries (THIRD_PARTY_EN.md)

🌐 [简体中文](THIRD_PARTY.md) ｜ **English**

Original repository code, instructional kernels, build scripts, and unit tests are released under the **MIT License** ([`LICENSE`](../../../LICENSE)). Original textbook prose, research handbooks, and instructional figures are released under **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](../../../LICENSE-DOCS)).

All bundled third-party components and any public short speech anchors introduced into the repository strictly retain their original upstream licenses and are never relicensed:

| Asset Path | Upstream Project | Original License | Notes & Verification Boundary |
|---|---|---|---|
| `scripts/vendor/mathjax-3.2.2/` | MathJax 3.2.2 SVG + WOFF fonts | **Apache-2.0** | Original `LICENSE` file preserved; byte-level SHA-256 verified by `build_pdf.py` |
| `scripts/vendor/mathjax-3.2.2/a11y/sre.js` and `sre/mathmaps/` | Speech Rule Engine (SRE) 4.0.6 | **Apache-2.0** | Original `SRE-LICENSE` preserved; provides accessible English speech descriptions for formulas in the compiled PDF |
| 141 upstream projects registered in `codes/chapters/ch00/SOURCES.lock.json` | Respective official GitHub / Hugging Face organizations | Itemized per entry (code license x weight license x data/dependency notes) | This repository bundles no upstream source code or model weights; verify code, weight, corpus, and embedded dependency licenses (e.g., InsightFace) independently before commercial use |
| Planned 16 real short audio anchors (specified alongside Chapter 13) | Restricted to 2–4 s excerpts from CC0 or CC-BY-4.0 public corpora | **CC0 / CC-BY-4.0** | Must register source URL, SHA-256 hash, clip start/end timestamps, and full attribution upon inclusion |
