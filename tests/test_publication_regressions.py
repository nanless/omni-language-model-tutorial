"""Permanent publication regression locks across figures, course home/labs, and chapter parity.

- Figure & translation regressions: fig56 4.36% (not stale 4.46%), fig138 5 greenhouse assumptions,
  and EN figure translation hygiene.
- Course home & lab regressions: README offline MathJax accuracy, Course Home SVG U+2225 removal
  & concise Panel 2 formula, and Lab 04 `#latencyLegend` + initial ready-state log text.
- Quickstart & parity regressions: `00a_quickstart.md` byte-identical executable `first_omni_lab.py`
  (exact Q=1..8 SNR & TTFA), 26 ZH / 26 EN chapter structural parity (338 anchors, exact equation tags,
  0 collapsed blockquote lists, 0 unescaped `|` in table math, 0 raw `snake_case = value` prose dumps,
  0 of 21 denylisted arXiv IDs, 0 of 6 retired acronyms), `E21-10` fault attribution + L1 precedence,
  Ch. 14 `arXiv:2609.26823` Geng et al., Ch. 9 ZH `E09-11` eviction boundary, and Ch. 19 EN `E19-10/11`
  explicit meter-to-cm conversions.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
import unittest

import numpy as np

from codes.chapters.appendix_b.core.cascade_triage import (
    diagnose_voice_fault,
    e20_10_v2v_tail_latency_attribution,
)
from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts import quality_check
from scripts.build_markdown_helpers import _math_ranges, code_block_ranges, render_markdown
from scripts.manifest_utils import (
    active_volume_keys,
    authored_chapters,
    authored_exercise_docs,
    authored_labs,
    authored_micro_simulators,
    authored_research,
    edition_cutoff_date,
    is_v3_active,
    load_manifest,
    pdf_delivery_mode,
    retired_lab_redirects,
    workflow_stage,
)

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS_ZH = ROOT / "chapters"
CHAPTERS_EN = ROOT / "chapters_en"

CJK_FULLWIDTH_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]"
)
SNAKE_CASE_DUMP_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+){2,}\s*=\s*-?\d+(?:\.\d+)?")


def _mask_fenced_code(text: str) -> str:
    chars = list(text)
    for start, end in code_block_ranges(text):
        for i in range(start, end):
            if chars[i] not in ("\n", "\r"):
                chars[i] = " "
    return "".join(chars)


def _find_unescaped_table_math_pipes(markdown_text: str) -> list[tuple[int, str]]:
    """Detect unescaped `|` inside LaTeX math spans on Markdown table lines."""
    masked = _mask_fenced_code(markdown_text)
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(masked.splitlines(), 1):
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        no_code = re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), stripped)
        for start, end in _math_ranges(no_code):
            span = no_code[start:end]
            if re.search(r"(?<!\\)\|", span):
                hits.append((lineno, span))
    return hits


def _find_snake_case_prose_dumps(markdown_text: str) -> list[tuple[int, str]]:
    """Detect raw Python `snake_case_metric = 12.34` test dumps leaked into prose/exercises."""
    masked = _mask_fenced_code(markdown_text)
    masked = re.sub(r"`[^`\n]+`", lambda m: " " * len(m.group(0)), masked)
    masked = re.sub(r"\$\$.*?\$\$", lambda m: re.sub(r"[^\n]", " ", m.group(0)), masked, flags=re.S)
    masked = re.sub(r"(?<!\\)\$[^$\n]+?(?<!\\)\$", lambda m: " " * len(m.group(0)), masked)
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(masked.splitlines(), 1):
        for m in SNAKE_CASE_DUMP_RE.finditer(line):
            hits.append((lineno, m.group(0)))
    return hits


class TestFigureAndTranslationRegressions(unittest.TestCase):
    """Locks in figure numerical, conceptual, and EN translation hygiene regressions."""

    def test_fig56_report_and_script_match_live_e11_12_simulation(self) -> None:
        from codes.chapters.ch10.core.grpo_dpo_diffro_toy import audio_reward_hacking_sim

        report_path = ROOT / "codes" / "chapters" / "ch10" / "reports" / "figure56_ch11_grpo_zero_variance_collapse.json"
        report = strict_json_loads(report_path.read_bytes())
        wer = report["metrics"]["guarded_final_wer_pct"]
        self.assertEqual(wer, 4.36)
        self.assertFalse(math.isclose(wer, 4.46, abs_tol=1e-3))
        self.assertEqual(report["metrics"]["guarded_final_mos"], 4.408)
        self.assertEqual(report["metrics"]["hacked_final_mos"], 3.267)

        # Check source script uses live E10-12 audio_reward_hacking_sim and dynamic annotation formatting
        script_text = (ROOT / "scripts" / "make_quant_part2.py").read_text(encoding="utf-8")
        m = re.search(r"def make_fig56_ch11_grpo_zero_variance_collapse.*?(?=\ndef |\Z)", script_text, re.S)
        self.assertIsNotNone(m)
        fn_src = m.group(0)
        self.assertIn("audio_reward_hacking_sim", fn_src)
        self.assertNotIn("4.46", fn_src)
        self.assertIn("{wer_guard[-1]:.2f}%", fn_src)
        self.assertIn("{mos_guard[-1]:.3f}", fn_src)
        rh_safe = audio_reward_hacking_sim(n_steps=90, lr=0.45, wer_weight=1.0, prosody_weight=0.8, beta_kl=0.025)
        self.assertEqual(round(float(rh_safe["traj_wer"][-1] * 100.0), 2), 4.36)
        self.assertEqual(round(float(rh_safe["traj_mos"][-1]), 3), 4.408)

        # EN translation table maps the live E10-12 annotation cleanly
        trans = strict_json_loads((ROOT / "scripts" / "figure_en_translations.json").read_bytes())
        self.assertIn("护栏稳升至 4.408", trans["exact"])
        self.assertEqual(trans["exact"]["护栏稳升至 4.408"], "Guarded rises to 4.408")

    def test_fig138_concept_script_has_five_assumptions_not_four(self) -> None:
        script_text = (ROOT / "scripts" / "concept_part4.py").read_text(encoding="utf-8")
        m = re.search(r"def make_fig138_concept_four_domain_shift_axes.*?(?=\ndef |\Z)", script_text, re.S)
        self.assertIsNotNone(m)
        fn_src = m.group(0)
        self.assertTrue(
            "五条「温室假设」" in fn_src or "五条「温室预设」" in fn_src,
            "fig138 must state five greenhouse assumptions/presets, not four",
        )
        self.assertNotIn("四条「温室假设」", fn_src)
        box_m = re.search(r"五条「温室[假预]设」.*?fc=TINTS", fn_src, re.S)
        self.assertIsNotNone(box_m)
        items = re.findall(r"•\s*[^\\\"\n]+", box_m.group(0))
        if not items:
            # Wave B compact hub lists all 5 greenhouse assumptions separated by `·`
            line_m = re.search(r"五条「温室[假预]设」\\n\"\s*\n\s*\"([^\"]+)\"", box_m.group(0))
            self.assertIsNotNone(line_m, f"Expected 5-item assumption line in fig138 hub: {box_m.group(0)!r}")
            items = [part.strip() for part in line_m.group(1).split("·") if part.strip()]
        self.assertEqual(len(items), 5, f"Expected 5 greenhouse assumptions in fig138, got {items}")

    def test_figure_en_translations_zero_cjk_arrows_and_order_projector(self) -> None:
        trans = strict_json_loads((ROOT / "scripts" / "figure_en_translations.json").read_bytes())
        all_en_values: list[tuple[str, str]] = [
            (f"exact[{k[:24]}]", v) for k, v in trans["exact"].items()
        ]
        for fig_key, overrides in trans["figure_overrides"].items():
            for k, v in overrides.items():
                all_en_values.append((f"override[{fig_key}][{k[:24]}]", v))

        self.assertGreater(len(all_en_values), 1000)
        for loc, val in all_en_values:
            self.assertIsNone(CJK_FULLWIDTH_RE.search(val), f"CJK leak at {loc}: {val!r}")
            self.assertNotIn("->", val, f"Raw ASCII '->' arrow at {loc}: {val!r}")
            self.assertNotIn("order projector", val.lower(), f"Mistranslation 'Order Projector' at {loc}: {val!r}")


class TestCourseHomeAndLabRegressions(unittest.TestCase):
    """Locks in README, Course Home SVG, and interactive Lab 04 regressions."""

    def test_readmes_state_offline_mathjax_and_never_claim_online_cdn(self) -> None:
        zh = (ROOT / "README.md").read_text(encoding="utf-8")
        en = (ROOT / "README_EN.md").read_text(encoding="utf-8")

        self.assertIn("离线 MathJax", zh)
        self.assertIn("零 CDN", zh)
        self.assertIn("offline MathJax", en)
        self.assertIn("zero CDN dependency", en)

        # A refreshed edition may retain earlier observation and paper dates.
        # Compare the publication labels, not every date in the documents.
        snapshot = strict_json_loads((ROOT / "reports/snapshots/2026-12.json").read_bytes())
        cutoff = snapshot["snapshot_date"]
        self.assertIn(f"信息截止日期：{cutoff}", zh)
        self.assertIn(f"Information cutoff: {cutoff}", en)
        for edition in ("", "_en"):
            for relative in (
                f"chapters{edition}/00_overview.md",
                f"codes/chapters/ch00/research{edition}/README.md",
                f"scripts/course_home{edition}/index.html",
                f"site{edition}/index.html",
            ):
                with self.subTest(surface=relative):
                    self.assertIn(cutoff, (ROOT / relative).read_text(encoding="utf-8"))
        for relative in ("reports/quant_part2_data.json", "reports/benchmark_sources.json"):
            self.assertEqual(strict_json_loads((ROOT / relative).read_bytes())["snapshot_date"], cutoff)

        forbidden = (
            "在线加载 MathJax",
            "联网加载 MathJax",
            "online MathJax",
            "MathJax CDN",
            "cdn.jsdelivr.net",
            "cdnjs.cloudflare.com",
        )
        for text, name in ((zh, "README.md"), (en, "README_EN.md")):
            for bad in forbidden:
                self.assertNotIn(bad.lower(), text.lower(), f"Forbidden online MathJax claim {bad!r} in {name}")

    def test_course_home_svgs_zero_u2225_and_concise_panel2_formula(self) -> None:
        svg_and_home_files = [
            *sorted((ROOT / "assets" / "readme").glob("*.svg")),
            ROOT / "scripts" / "course_home" / "index.html",
            ROOT / "scripts" / "course_home_en" / "index.html",
            ROOT / "assets" / "readme" / "course-intro.html",
            ROOT / "assets" / "readme" / "course-intro-en.html",
        ]
        for path in svg_and_home_files:
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2225", content, f"U+2225 (∥) glyph leaked in {path.relative_to(ROOT)}")

        # v2.0 course_home & course-intro feature the 3-track guided architecture and duplex latency bars
        for home_path in (
            ROOT / "scripts" / "course_home" / "index.html",
            ROOT / "scripts" / "course_home_en" / "index.html",
            ROOT / "assets" / "readme" / "course-intro.html",
            ROOT / "assets" / "readme" / "course-intro-en.html",
        ):
            content = home_path.read_text(encoding="utf-8")
            for track_id in ("weekend", "agent", "research"):
                self.assertIn(f'data-track-card="{track_id}"', content, f"Missing track card {track_id} in {home_path.relative_to(ROOT)}")
            self.assertIn("320 ms", content, f"Missing 320 ms duplex latency anchor in {home_path.relative_to(ROOT)}")

    def test_lab04_contains_latency_legend_and_nonempty_initial_ready_log(self) -> None:
        lab04 = (ROOT / "assets" / "readme" / "lab" / "lab04_duplex_latency_bargein.html").read_text(encoding="utf-8")
        self.assertIn('id="latencyLegend"', lab04)
        self.assertIn('getElementById("latencyLegend")', lab04)
        self.assertIn('id="eventLog"', lab04)
        self.assertIn("function renderLog()", lab04)
        self.assertIn('el.className = "log is-ready"', lab04)
        self.assertIn("就绪（${modeName}", lab04)
        self.assertIn("Ready (${modeName}", lab04)
        # Verify applyLang() / renderStatic() invoke renderLog() on initialization
        self.assertIn("renderLog();", lab04)


class TestQuickstartAndParityRegressions(unittest.TestCase):
    """Locks in quickstart, bilingual chapter parity, triage, and targeted chapter regressions."""

    def test_00a_quickstart_first_omni_lab_byte_identical_and_exact_metrics(self) -> None:
        zh_md = (CHAPTERS_ZH / "00a_quickstart.md").read_text(encoding="utf-8")
        en_md = (CHAPTERS_EN / "00a_quickstart.md").read_text(encoding="utf-8")
        zh_blocks = re.findall(r"```python\r?\n(.*?)```", zh_md, re.S)
        en_blocks = re.findall(r"```python\r?\n(.*?)```", en_md, re.S)
        self.assertEqual(len(zh_blocks), 2)
        self.assertEqual(len(en_blocks), 2)
        self.assertEqual(zh_blocks[0], en_blocks[0])
        self.assertEqual(zh_blocks[1], en_blocks[1])

        wav_out = ROOT / "first_vowel.wav"
        existed_before = wav_out.exists()
        try:
            for label, code in (("ZH", zh_blocks[0]), ("EN", en_blocks[0])):
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=True,
                )
                out = proc.stdout
                for expected in (
                    "Q=1", "6.86 dB",
                    "Q=2", "8.99 dB",
                    "Q=4", "12.22 dB",
                    "Q=8", "15.19 dB",
                    "1150 ms",
                    "320 ms",
                    "3.59x",
                ):
                    self.assertIn(expected, out, f"[{label}] Missing expected quickstart output {expected!r}\nFull stdout:\n{out}")

            for label, code in (("ZH", zh_blocks[1]), ("EN", en_blocks[1])):
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=True,
                )
                out = proc.stdout
                for expected in (
                    "SR=16000 Hz",
                    "ch=1",
                    "dur=3.20 s",
                    "RMS=-18.38 dBFS",
                    "peak=0.683",
                    "clips=0",
                ):
                    self.assertIn(expected, out, f"[{label}] Missing expected WAV audit output {expected!r}\nFull stdout:\n{out}")
        finally:
            if not existed_before and wav_out.exists():
                wav_out.unlink()

    def test_26_zh_and_26_en_chapters_parity_and_whole_book_hygiene(self) -> None:
        from scripts.manifest_utils import quality_floors

        manifest = load_manifest()
        floors = quality_floors(manifest)
        expected_names = sorted(ch["file"] for ch in authored_chapters(manifest))
        zh_files = sorted(CHAPTERS_ZH.glob("*.md"))
        en_files = sorted(CHAPTERS_EN.glob("*.md"))
        self.assertGreaterEqual(len(expected_names), floors["min_chapters"])
        self.assertEqual([p.name for p in zh_files], expected_names)
        self.assertEqual([p.name for p in zh_files], [p.name for p in en_files])

        # Detector self-tests (prove detectors actually fail on bad mutations!)
        self.assertTrue(_find_unescaped_table_math_pipes("| $p(x | y)$ | ok |"))
        self.assertFalse(_find_unescaped_table_math_pipes(r"| $p(x \mid y)$ | $\$0.06$ |"))
        self.assertTrue(_find_snake_case_prose_dumps("Measured casc_p95_ms = 1234.5 in run."))
        self.assertFalse(_find_snake_case_prose_dumps("Code `casc_p95_ms = 1234.5` is allowed."))

        deny_arxiv = set(manifest.get("denylisted_arxiv_ids", [])) | {
            "1906.06735", "1909.06249", "1911.01262", "2111.09348",
            "2309.06824", "2309.10185", "2310.17577", "2401.16247",
            "2404.09839", "2406.14606", "2409.15258", "2410.18558",
            "2502.03613", "2502.17515", "2503.01799", "2505.11581",
            "2509.04499", "2601.11659", "2606.13477", "2609.11919",
            "2610.07823",
        }
        retired_acronyms = set(manifest.get("retired_acronyms", [])) | {
            "AudioSafe", "SafetyBench-Audio", "LongAudioBench",
            "ComplexBench-Audio", "AudioToolBench", "FLEURS-ST",
        }
        deny_arxiv_re = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in sorted(deny_arxiv)) + r")\b")
        retired_re = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in sorted(retired_acronyms)) + r")\b")

        total_ex_zh = 0
        total_ex_en = 0
        total_tag_zh = 0
        total_tag_en = 0

        for zh_path, en_path in zip(zh_files, en_files):
            zh_text = zh_path.read_text(encoding="utf-8")
            en_text = en_path.read_text(encoding="utf-8")

            # 1. Exact <a id="eXX-YY"></a> parity
            z_ex = re.findall(r'<a id="(e\d{2}[a-z]?-\d{2})"></a>', zh_text)
            e_ex = re.findall(r'<a id="(e\d{2}[a-z]?-\d{2})"></a>', en_text)
            self.assertEqual(z_ex, e_ex, f"Exercise anchor mismatch in {zh_path.name}")
            total_ex_zh += len(z_ex)
            total_ex_en += len(e_ex)

            # 2. Exact \tag{...} parity
            z_tags = re.findall(r"\\tag\{([^}]+)\}", zh_text)
            e_tags = re.findall(r"\\tag\{([^}]+)\}", en_text)
            self.assertEqual(z_tags, e_tags, f"Equation \\tag mismatch in {zh_path.name}")
            total_tag_zh += len(z_tags)
            total_tag_en += len(e_tags)

            for path, text in ((zh_path, zh_text), (en_path, en_text)):
                rel = path.relative_to(ROOT).as_posix()
                masked = _mask_fenced_code(text)

                # 3. Zero collapsed blockquote bullet lists in Markdown AND rendered HTML
                lines = masked.splitlines()
                bq_chunks: list[str] = []
                cur_bq: list[str] = []
                for idx, cur_l in enumerate(lines):
                    if cur_l.startswith(">"):
                        cur_bq.append(cur_l)
                        if idx > 0:
                            prev_l = lines[idx - 1]
                            if (
                                prev_l.startswith(">")
                                and prev_l[1:].strip()
                                and not re.match(r"^>\s*(?:[-*+]|\d+\.)\s+", prev_l)
                                and re.match(r"^>\s*[-*+]\s+\S", cur_l)
                            ):
                                self.fail(f"Collapsed blockquote bullet list in {rel}:{idx + 1}: {cur_l!r}")
                    elif cur_bq:
                        bq_chunks.append("\n".join(cur_bq))
                        cur_bq = []
                if cur_bq:
                    bq_chunks.append("\n".join(cur_bq))

                if bq_chunks:
                    rendered_bqs = render_markdown("\n\n".join(bq_chunks))
                    for bq in re.findall(r"<blockquote>.*?</blockquote>", rendered_bqs, re.S):
                        for para in re.findall(r"<p>(.*?)</p>", bq, re.S):
                            self.assertIsNone(
                                re.search(r"\n[ \t]*(?:[-*+]|\d+\.)[ \t]+\S", para),
                                f"Collapsed blockquote list in rendered HTML for {rel}: {para[:100]!r}",
                            )

                # 4. Zero unescaped `|` inside LaTeX math on Markdown table lines
                pipe_hits = _find_unescaped_table_math_pipes(text)
                self.assertEqual(pipe_hits, [], f"Unescaped | in table math in {rel}: {pipe_hits[:3]}")

                # 5. Zero raw Python snake_case = value test dumps in prose/exercises
                dump_hits = _find_snake_case_prose_dumps(text)
                self.assertEqual(dump_hits, [], f"Raw snake_case = value dump in {rel}: {dump_hits[:3]}")

                # 6. Zero denylisted arXiv IDs & zero retired acronyms (even inside References!)
                self.assertIsNone(deny_arxiv_re.search(masked), f"Denylisted arXiv ID in {rel}")
                self.assertIsNone(retired_re.search(masked), f"Retired acronym in {rel}")

        # Also include standalone v2.0 exercise workbooks (exercises/ & exercises_en/) for exercise anchor parity
        ex_zh_dir = ROOT / "exercises"
        ex_en_dir = ROOT / "exercises_en"
        if ex_zh_dir.is_dir() and ex_en_dir.is_dir():
            ex_zh_files = sorted(ex_zh_dir.glob("ex*.md"))
            ex_en_files = sorted(ex_en_dir.glob("ex*.md"))
            self.assertEqual([p.name for p in ex_zh_files], [p.name for p in ex_en_files])
            for z_p, e_p in zip(ex_zh_files, ex_en_files):
                z_ex = re.findall(r'<a id="(e\d{2}[a-z]?-\d{2})"></a>', z_p.read_text(encoding="utf-8"))
                e_ex = re.findall(r'<a id="(e\d{2}[a-z]?-\d{2})"></a>', e_p.read_text(encoding="utf-8"))
                self.assertEqual(z_ex, e_ex, f"Exercise anchor mismatch in {z_p.name}")
                total_ex_zh += len(z_ex)
                total_ex_en += len(e_ex)

        self.assertGreaterEqual(total_ex_zh, floors["min_exercises"])
        self.assertEqual(total_ex_zh, total_ex_en)
        self.assertGreaterEqual(total_tag_zh, floors["min_equations"])
        self.assertEqual(total_tag_zh, total_tag_en)

    def test_architecture_x1_manifest_denylist_and_retired_acronyms_baselines(self) -> None:
        from scripts.manifest_utils import quality_floors

        manifest = load_manifest()
        floors = quality_floors(manifest)
        chapters = authored_chapters(manifest)
        handbooks = authored_research(manifest)
        self.assertGreaterEqual(len(chapters), floors["min_chapters"])
        self.assertGreaterEqual(len(handbooks), floors["min_research_handbooks"])

        ids = [ch["id"] for ch in chapters]
        by_id = {ch["id"]: ch for ch in chapters}
        self.assertNotIn("ch10a", ids)
        idx_09 = ids.index("ch09")
        self.assertEqual(ids[idx_09 : idx_09 + 6], ["ch09", "ch10", "ch11", "ch12", "ch13", "ch14"])

        figs_by_id = {f["id"]: f for f in manifest["figures"]}
        if is_v3_active(manifest):
            self.assertEqual(len(chapters), 44)
            self.assertEqual(len(handbooks), 8)
            ex_docs = authored_exercise_docs(manifest)
            self.assertEqual(len(ex_docs), 39)
            self.assertEqual(sum(1 for e in ex_docs if str(e["file"]).startswith("ex")), 38)
            self.assertIn("capstones.md", {e["file"] for e in ex_docs})
            self.assertEqual(len(authored_labs(manifest)), 6)
            self.assertEqual(len(authored_micro_simulators(manifest)), 8)
            self.assertEqual(len(retired_lab_redirects(manifest)), 4)
            self.assertEqual(len(active_volume_keys(manifest)), 9)
            self.assertEqual(pdf_delivery_mode(manifest), "release-manifest")

            ch09 = by_id["ch09"]
            self.assertEqual(ch09["file"], "09_speaker-diarization-tse-avsr.md")
            self.assertEqual(ch09["html"], "09_speaker-diarization-tse-avsr.html")
            self.assertEqual(ch09["topic_no"], 9)

            self.assertEqual(by_id["ch10"]["file"], "10_general-audio-sed-music-lalm.md")
            self.assertEqual(by_id["ch11"]["file"], "11_paralinguistics-emotion-asa.md")
            self.assertEqual(by_id["ch18"]["file"], "18_full-duplex-16step-webrtc-svad.md")
            self.assertEqual(by_id["ch21"]["file"], "21_voice-agents-frameworks-edge-cases.md")
            ch23 = by_id["ch23"]
            self.assertEqual(ch23["file"], "23_data-pipelines-omni-pretraining.md")
            self.assertEqual(ch23["html"], "23_data-pipelines-omni-pretraining.html")
            self.assertEqual(ch23["gate"], "Gate 2b")

            for fid in ("fig54", "fig55", "fig122"):
                self.assertEqual(
                    figs_by_id[fid]["chapter"],
                    "23_data-pipelines-omni-pretraining.md",
                )
        else:
            ch09 = chapters[idx_09]
            self.assertEqual(ch09["file"], "09_full-duplex-dialogue.md")
            self.assertEqual(ch09["html"], "09_full-duplex-dialogue.html")
            self.assertEqual(ch09["topic_no"], 9)

            ch10 = chapters[idx_09 + 1]
            self.assertEqual(ch10["file"], "10_voice-agent-engineering.md")
            self.assertEqual(ch10["html"], "10_voice-agent-engineering.html")

            ch11 = chapters[idx_09 + 2]
            self.assertEqual(ch11["file"], "11_data-engineering-and-multimodal-pretraining.md")
            self.assertEqual(ch11["html"], "11_data-engineering-and-multimodal-pretraining.html")
            self.assertEqual(ch11["gate"], "Gate 2b")

            for fid in ("fig54", "fig55", "fig122"):
                self.assertEqual(
                    figs_by_id[fid]["chapter"],
                    "11_data-engineering-and-multimodal-pretraining.md",
                )

        self.assertEqual(handbooks[-1]["id"], "hb07")
        self.assertEqual(handbooks[-1]["file"], "07_capstone_voice_agent_and_omni_sft.md")
        self.assertEqual(handbooks[-1]["html"], "07_capstone_voice_agent_and_omni_sft.html")

        self.assertEqual(len(manifest["denylisted_arxiv_ids"]), 21)
        self.assertEqual(set(manifest["denylisted_arxiv_ids"]), set(quality_check.DENYLISTED_ARXIV_IDS))
        self.assertEqual(len(manifest["retired_acronyms"]), 6)
        self.assertEqual(set(manifest["retired_acronyms"]), set(quality_check.RETIRED_ACRONYMS))
        self.assertRegex(edition_cutoff_date(manifest), r"^\d{4}-\d{2}-\d{2}$")
        self.assertIn(workflow_stage(manifest), {"zh_rewrite", "bilingual_release"})

    def test_e20_10_fault_code_and_l1_precedence_over_l5_tail_latency(self) -> None:
        res = e20_10_v2v_tail_latency_attribution()
        self.assertEqual(res["id"], "E21-10")
        self.assertEqual(res["layer"], "L5_DUPLEX_ROLLBACK_TRANSPORT")
        self.assertEqual(res["fault_code"], "V2V_TAIL_LATENCY_AMPLIFICATION")
        self.assertNotEqual(res["fault_code"], "BACKCHANNEL_FALSE_INTERRUPTION")

        # Isolated L5 tail latency triggers V2V_TAIL_LATENCY_AMPLIFICATION
        l5_only = diagnose_voice_fault({"v2v_p95_ms": 1400.0})
        self.assertEqual(l5_only["layer"], "L5_DUPLEX_ROLLBACK_TRANSPORT")
        self.assertEqual(l5_only["fault_code"], "V2V_TAIL_LATENCY_AMPLIFICATION")

        # L1 physical faults MUST strictly dominate L5 v2v_p95_ms=1400.0
        l1_aec = diagnose_voice_fault({"erle_db": 3.0, "v2v_p95_ms": 1400.0})
        self.assertEqual(l1_aec["layer"], "L1_ACOUSTIC_CLIENT")
        self.assertEqual(l1_aec["fault_code"], "AEC_REFERENCE_BYPASS")

        l1_bw = diagnose_voice_fault({"effective_bw_hz": 3400.0, "v2v_p95_ms": 1400.0})
        self.assertEqual(l1_bw["layer"], "L1_ACOUSTIC_CLIENT")
        self.assertEqual(l1_bw["fault_code"], "HFP_OR_PSTN_NARROWBAND")

    def test_ch12_references_cite_geng_arxiv_2609_26823(self) -> None:
        manifest = load_manifest()
        serving_file = (
            "22_streaming-serving-quant-rollback.md"
            if is_v3_active(manifest)
            else "14_streaming-serving-edge.md"
        )
        for path in (
            CHAPTERS_ZH / serving_file,
            CHAPTERS_EN / serving_file,
        ):
            text = path.read_text(encoding="utf-8")
            matching_lines = [
                ln for ln in text.splitlines()
                if "arXiv:2609.26823" in ln
                and "Geng, M." in ln
                and "Qwen2-Audio Quantization Case Study" in ln
            ]
            self.assertTrue(
                matching_lines,
                f"Missing exact Geng et al. arXiv:2609.26823 reference in {path.relative_to(ROOT)}",
            )

    def test_ch11_zh_e11_11_pinned_cosines_and_eviction_boundary(self) -> None:
        manifest = load_manifest()
        if is_v3_active(manifest):
            text = (
                (CHAPTERS_ZH / "19_full-duplex-parallel-tdm-continuous.md").read_text(encoding="utf-8")
                + "\n"
                + (ROOT / "exercises" / "ex19_full-duplex-parallel-tdm-continuous.md").read_text(encoding="utf-8")
            )
            m = re.search(r'<a id="e19-04"></a>.*?(?=<a id="e19-05"></a>|\Z)', text, re.S)
            self.assertIsNotNone(m)
            sec = m.group(0)
            self.assertIn("E09-11", sec)
            self.assertRegex(sec, r"t\s*=\s*64\.\.79[^\n]*逐出")
        else:
            text = (
                (CHAPTERS_ZH / "09_full-duplex-dialogue.md").read_text(encoding="utf-8")
                + "\n"
                + (ROOT / "exercises" / "ex09_full-duplex-dialogue.md").read_text(encoding="utf-8")
            )
            m = re.search(r'<a id="e09-11"></a>.*?(?=<a id="e09-12"></a>|\Z)', text, re.S)
            self.assertIsNotNone(m)
            sec = m.group(0)
            self.assertRegex(sec, r"第\s*`?64`?\s*步[^\n]*15\s*槽[^\n]*第\s*`?79`?\s*步[^\n]*逐出")
        self.assertRegex(sec, r"t\s*=\s*80,\s*239|80、239")
        self.assertIn("0.865233", sec)
        self.assertIn("0.877110", sec)
        self.assertIn("0.323659", sec)
        self.assertIn("0.271385", sec)
        self.assertIn("-0.121553", sec)
        self.assertIn("0.014141", sec)
        self.assertNotIn("稳居 $0.87$ 以上", sec)

    def test_ch17_en_e17_10_and_e17_11_explicit_meter_to_cm_conversions(self) -> None:
        manifest = load_manifest()
        if is_v3_active(manifest):
            ch_text = (CHAPTERS_EN / "37_elective-spatial-arrays-avatars-embodied.md").read_text(encoding="utf-8")
            ex_text = (ROOT / "exercises_en" / "ex37_elective-spatial-arrays-avatars-embodied.md").read_text(encoding="utf-8")
            text = ch_text + "\n" + ex_text
            self.assertIn(r"0.35\ \mathrm{m/s}", ch_text)
            self.assertIn(r"2.5\ \mathrm{m/s^2}", ch_text)
            self.assertIn("2.45 cm", ch_text)
            self.assertIn("33.43 cm", ch_text)
            self.assertIn("4.725 cm", ex_text)
            self.assertIn("50.925 cm", ex_text)
            self.assertIn("320 ms", ch_text)
            self.assertIn("11.2 cm", ch_text)
            self.assertIn("0.35 m/s", ch_text)
            self.assertNotIn("0.112 cm", text)
        else:
            text = (
                (CHAPTERS_EN / "19_embodied-av-avatars-gui-agents.md").read_text(encoding="utf-8")
                + "\n"
                + (ROOT / "exercises_en" / "ex19_embodied-av-avatars-gui-agents.md").read_text(encoding="utf-8")
            )
            m10 = re.search(r'<a id="e19-10"></a>.*?(?=<details><summary>Extended|<a id="e19-|\Z)', text, re.S)
            m11 = re.search(r'<a id="e19-11"></a>.*?(?=<a id="e19-12"></a>|\Z)', text, re.S)
            self.assertIsNotNone(m10)
            self.assertIsNotNone(m11)
            sec10 = m10.group(0)
            sec11 = m11.group(0)
            self.assertIn(r"0.35\ \mathrm{m/s}", sec10)
            self.assertIn(r"2.5\ \mathrm{m/s^2}", sec10)
            self.assertIn(r"2d_{\mathrm{clear}}/a_{\mathrm{brake}} = 0.12", sec10)
            self.assertIn(r"0.35^2/(2\times 2.5)", sec10)
            self.assertIn(r"\mathbf{2.45\ \mathrm{cm}}", sec10)
            self.assertIn(r"4.725\ \mathrm{cm}", sec10)
            self.assertIn("33.425 cm", sec10)
            self.assertIn("50.925 cm", sec10)
            self.assertIn("0.35 m/s", sec11)
            self.assertIn("320.0 ms", sec11)
            self.assertIn(r"0.35\times 0.320 = \mathbf{11.20\ \mathrm{cm}}", sec11)
            self.assertNotIn("0.112 cm", sec11)


if __name__ == "__main__":
    unittest.main()
