# Third-Party Components, Public Data & License Boundaries (THIRD_PARTY_EN.md)

🌐 [简体中文](THIRD_PARTY.md) ｜ **English**

Original repository code, instructional kernels, build scripts, and unit tests are released under the **MIT License** ([`LICENSE`](../../../LICENSE)). Original textbook prose, research handbooks, and instructional figures are released under **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](../../../LICENSE-DOCS)). See the repository-root overview notice at [`THIRD_PARTY.md`](../../../THIRD_PARTY.md).

All bundled third-party components and any public short speech anchors introduced into the repository strictly retain their original upstream licenses and are never relicensed:

| Asset Path | Upstream Project | Original License | Notes & Verification Boundary |
|---|---|---|---|
| `scripts/vendor/mathjax-3.2.2/` | MathJax 3.2.2 SVG + WOFF fonts | **Apache-2.0** | Original `LICENSE` file preserved; `build_pdf.py` byte-verifies SHA-256 on the 7 active SVG/SRE/metric-font files while checking `LICENSE` and the 22 legacy WOFF fonts for existence and non-empty integrity |
| `scripts/vendor/mathjax-3.2.2/a11y/sre.js` and `sre/mathmaps/` | Speech Rule Engine (SRE) 4.0.6 | **Apache-2.0** | Original `SRE-LICENSE` preserved; provides accessible English speech descriptions for formulas in the compiled PDF |
| `assets/audio/real_voice/` (9 clips `rv_00{1..3}_{20,50,80}.wav` + `MANIFEST.json`) | Internet Archive LibriVox `sestinas_1808_librivox` | **Public Domain Mark 1.0** | Nine bundled 2.4 s 16 kHz mono human speech excerpts (~0.66 MiB total) with SHA-256 provenance manifest |
| 268 upstream projects registered in `codes/chapters/ch00/SOURCES.lock.json` (v2.1) | Respective official GitHub / Hugging Face organizations (Cat 1–Cat 9, including Chapter 17's 4 discrete-diffusion repositories `C2-44`–`C2-47`) | Itemized per entry (code license x weight license x data/dependency notes) | All 268 repositories are pinned to real 40-hex commit SHAs (0 `unverified_upstream`) and fetched on demand without bundling source or weights via [`upstream/fetch_upstreams.py`](upstream/fetch_upstreams.py) with `GIT_LFS_SKIP_SMUDGE=1` and 42 binary sparse-exclusion rules. Five license tiers split into 197 `permissive` + 4 `weak_copyleft` = 201 default-fetchable repos and 2 `strong_copyleft` + 65 `non_commercial_research` = 67 opt-in repos: `strong_copyleft` isolates `C9-08 Plachtaa/seed-vc` (GPL-3.0) and `C4-07 unslothai/unsloth` (AGPL-3.0 Studio/CLI, requiring `--allow-copyleft`), while `non_commercial_research` requires `--allow-non-commercial`. Audit `L01`–`L25` across code, weight, corpus, and dependency layers before commercial use |
| Planned 16 real short audio anchors (specified alongside Chapter 15 `§15.1.2` and HB-05) | Restricted to 2–4 s excerpts from CC0 or CC-BY-4.0 public corpora | **CC0 / CC-BY-4.0** | Must register source URL, SHA-256 hash, clip start/end timestamps, and full attribution upon inclusion |
