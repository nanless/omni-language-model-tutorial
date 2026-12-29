"""Phase 4 regression test suite for omni-language-model-tutorial.

Covers:
  1. Default `--mode ref` non-regression & stdlib-only `cli_runner.py` (`0` numpy import).
  2. `ISS-P2-05` & `ISS-P2-03` closure:
     - `ch09` public `solve_e09_01..12` matching `_run_e09_01..12`.
     - `appendix_c.verify_gate3` exports `verify_sec_22_1..6_*` + `verify_sec_21_1..6_*` aliases.
     - 8 renamed audio generators (`ch10,ch11,ch12,ch13,ch15,ch16,ch17,ch19`) export
       `synthesize_all_chNN_assets` + backward-compatible legacy aliases.
  3. 18/18 bilingual audio `--guide --lang {zh,en}` (0 CJK in EN, MANIFEST filename parity).
  4. 6-suite parameterized audio tweak-and-listen (`ch00, ch03, ch05, ch12, ch13, ch15`):
     shared `export_gain`, physical difference, zero clipping, `MANIFEST.json` hash/bytes parity,
     zero fabricated `mos`, offline `index.html` (0 CDN, 0 autoplay, `.vol-warn`), and negative
     tests (`rc == 2` on out-of-range values and refusing canonical `audio/` destination).
  5. `HB-07` & `HB-05` beginner guide bilingual & site parity checks (locked H2s,
     `phantom_rollback.py`, `ModuleNotFoundError` guard, `Stage A..D`, 6-dim rubric, 0 EN CJK,
     0 forbidden ZH calques, 0 `>7`-col tables, 0 `<ol start="2">`).
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.manifest_utils import is_v3_active

IS_V3_ACTIVE = is_v3_active()

V3_HB07_LOCKED_H2_ZH = [
    "1. 总览、五营串联架构与硬件分级",
    "2. 五大实战营总控入口、实麦原型与实跑验收",
    "3. 两大核心工程暗坑解析与六级排障速查",
    "4. 毕业验收量表、反思自检与 `CAP-01..16` 大题总索引",
    "延伸与关联导航",
]
V3_HB07_LOCKED_H2_EN = [
    "1. Overview, Five-Workshop Topology and Hardware Tiers",
    "2. Five Workshops, Live-Mic Prototype and Verified Baselines",
    "3. Two Critical Engineering Pitfalls and Six-Layer Triage Map",
    "4. Capstone Grading Rubric, Reflection and `CAP-01..16` Index",
    "Further Navigation",
]
V3_HB05_LOCKED_H2_ZH = [
    "1. 学习者起步：30 分钟实操路线与统一 CLI 速查卡（`[A-一手源码核验]`）",
    "2. 全书 v3.0 全部 38 册独立题解（420 题）、16 道大题与纯 NumPy 内核总表（`[A-一手源码核验]`）",
    "3. 全书 18 套真实母源确定性对照音频（112 段 WAV）与 `--guide` 盲听导览（`[A-一手源码核验]`）",
    "4. 随仓音频库：162 段 WAV（Audio Pack v2 + 母源 + 切片 + 章级对照）与 120 段共享增益 Opus 真声库（`[A-一手源码核验]`）",
    "5. 18 枚免安装离线交互浏览器工具（6 个综合实验室 + 12 枚分章微仿真器）与校验指南（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）",
    "6. 维护者参考：`io_contracts.py` 安全契约与全仓 CI 校验（`[A-一手源码核验]`）",
    "延伸与关联导航",
]
V3_HB05_LOCKED_H2_EN = [
    "1. Learner Onboarding: 30-Minute Route and Unified CLI Card (`[A-Source Verified]`)",
    "2. Canonical v3.0 Map: All 38 Standalone Workbooks (420 Exercises), 16 Capstones and Pure-NumPy Kernels (`[A-Source Verified]`)",
    "3. All 18 Real-Source Deterministic Contrastive Audio Suites (112 WAVs) and `--guide` Audition (`[A-Source Verified]`)",
    "4. Bundled Audio Library: 162 WAVs (Audio Pack v2, Masters, Excerpts, Suites) and 120 Shared-Gain Opus Clips (`[A-Source Verified]`)",
    "5. 18 Zero-Install Offline Interactive Browser Tools (6 Full Labs + 12 Micro-Simulators) and Verification Guide (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)",
    "6. Maintainer Reference: `io_contracts.py` Safety Contracts and Repo-Wide CI (`[A-Source Verified]`)",
    "Further Navigation",
]

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
FORBIDDEN_ZH_CALQUES = (
    "词元",
    "分词器",
    "屋顶线",
    "预填充",
    "奖励黑客",
    "批大小",
    "反义采样",
    "曝光偏差",
)

RENAMED_AUDIO_CHAPTERS = ("ch10", "ch11", "ch12", "ch13", "ch15", "ch16", "ch17", "ch19")
SAMPLE_RUNNERS = (
    "codes.chapters.ch00.chapter00_exercises",
    "codes.chapters.ch03.chapter03_experiments",
    "codes.chapters.ch09.chapter09_experiments",
    "codes.chapters.ch12.chapter12_experiments",
    "codes.chapters.appendix_c.verify_gate3",
)
CUSTOM_AUDIO_CASES = (
    ("ch00", ["--custom-sr", "4000", "--custom-bits", "4"], ["--custom-bits", "99"]),
    ("ch03", ["--custom-q", "2", "--custom-overlap-ms", "0"], ["--custom-q", "999"]),
    ("ch05", ["--custom-snr-db", "0", "--custom-sir-db", "-3"], ["--custom-snr-db", "999"]),
    ("ch12", ["--custom-loss-rate", "0.15", "--custom-burst-prob", "0.5"], ["--custom-loss-rate", "2.5"]),
    ("ch13", ["--custom-vocoder-bits", "4", "--custom-ode-steps", "2"], ["--custom-vocoder-bits", "99"]),
    (
        "ch15",
        ["--custom-rt60", "0.6", "--custom-azimuth-deg", "-60", "--custom-comb-ms", "10"],
        ["--custom-rt60", "-5"],
    ),
)


def _audio_modules() -> list[tuple[str, str]]:
    items = []
    for path in sorted((ROOT / "codes/chapters").glob("ch*/examples/generate_ch*_audio.py")):
        ch = path.parents[1].name
        mod = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        items.append((ch, mod))
    return items


def _read_pcm16_wav(path: Path) -> tuple[int, int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        assert sw == 2, f"{path}: expected 16-bit PCM, got {sw * 8}-bit"
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2")
    if nch > 1:
        pcm = pcm.reshape(-1, nch)
    return sr, nch, pcm


def _check_no_mos_keys(testcase: unittest.TestCase, obj: object, ctx: str) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            testcase.assertIsNone(re.search(r"(^|[^a-z])(mos|dnsmos|utmos|nisqa|polqa|pesq)([^a-z]|$)", str(k).lower()), f"Fabricated MOS-like key {k!r} in {ctx}")
            _check_no_mos_keys(testcase, v, ctx)
    elif isinstance(obj, list):
        for item in obj:
            _check_no_mos_keys(testcase, item, ctx)


def _extract_h2s(text: str) -> list[str]:
    return [line[3:].strip() for line in text.splitlines() if line.startswith("## ")]


class TestDefaultRefModeAndStdlib(unittest.TestCase):
    """cli_runner.py remains stdlib-only and --mode ref matches default no-flag output."""

    def test_cli_runner_has_no_numpy_import(self) -> None:
        path = ROOT / "codes/chapters/ch00/cli_runner.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("numpy"), "cli_runner.py must not import numpy")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith("numpy"), "cli_runner.py must not import numpy")

    def test_mode_ref_matches_default_output(self) -> None:
        for mod in SAMPLE_RUNNERS:
            p_def = subprocess.run(
                [sys.executable, "-m", mod, "--list", "--lang", "en"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            p_ref = subprocess.run(
                [sys.executable, "-m", mod, "--mode", "ref", "--list", "--lang", "en"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p_def.returncode, 0, f"{mod} default failed: {p_def.stderr}")
            self.assertEqual(p_ref.returncode, 0, f"{mod} --mode ref failed: {p_ref.stderr}")
            self.assertEqual(p_def.stdout, p_ref.stdout, f"{mod}: --mode ref output drifted from default")


class TestPublicExportsAndAliasesClosure(unittest.TestCase):
    """ISS-P2-05 (ch09 public solves) & ISS-P2-03 (appendix_c + 8 audio generators)."""

    def test_ch09_exports_solve_e09_01_to_12(self) -> None:
        mod = importlib.import_module("codes.chapters.ch09.chapter09_experiments")
        for idx in range(1, 13):
            pub = getattr(mod, f"solve_e09_{idx:02d}", None)
            priv = getattr(mod, f"_run_e09_{idx:02d}", None)
            self.assertTrue(callable(pub), f"Missing public solve_e09_{idx:02d}")
            self.assertTrue(callable(priv), f"Missing private _run_e09_{idx:02d}")
            self.assertEqual(pub(trace=False, lang="zh"), priv(trace=False, lang="zh"), f"solve_e09_{idx:02d} zh output mismatch")
            self.assertEqual(pub(trace=False, lang="en"), priv(trace=False, lang="en"), f"solve_e09_{idx:02d} en output mismatch")

    def test_appendix_c_verify_gate3_exports_22_and_21_aliases(self) -> None:
        mod = importlib.import_module("codes.chapters.appendix_c.verify_gate3")
        names = [n for n in dir(mod) if callable(getattr(mod, n))]
        for sec in range(1, 7):
            sec22 = [n for n in names if n.startswith(f"verify_sec_22_{sec}_")]
            sec21 = [n for n in names if n.startswith(f"verify_sec_21_{sec}_")]
            self.assertTrue(sec22, f"Missing verify_sec_22_{sec}_* in verify_gate3")
            self.assertTrue(sec21, f"Missing backward-compatible alias verify_sec_21_{sec}_* in verify_gate3")

    def test_eight_audio_generators_export_matching_name_and_legacy_alias(self) -> None:
        for ch in RENAMED_AUDIO_CHAPTERS:
            mod = importlib.import_module(f"codes.chapters.{ch}.examples.generate_{ch}_audio")
            canonical = f"synthesize_all_{ch}_assets"
            self.assertTrue(callable(getattr(mod, canonical, None)), f"{ch}: missing {canonical}")
            legacy = [
                n for n in dir(mod)
                if n.startswith("synthesize_all_ch") and n.endswith("_assets") and n != canonical
            ]
            self.assertTrue(legacy, f"{ch}: missing backward-compatible legacy alias for {canonical}")


class TestBilingualAudioGuideAndCustomTweak(unittest.TestCase):
    """18/18 --guide --lang {zh,en} and 6-suite --custom-* tweak-and-listen checks."""

    def test_all_18_audio_guides_bilingual_and_manifest_parity(self) -> None:
        mods = _audio_modules()
        self.assertEqual(len(mods), 18, f"Expected 18 audio generators, found {len(mods)}")
        for ch, mod in mods:
            manifest_path = ROOT / "codes/chapters" / ch / "audio/MANIFEST.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = manifest.get("files") or manifest.get("clips") or manifest.get("assets") or []
            if isinstance(files, dict):
                expected_wavs = set(files.keys())
            else:
                expected_wavs = {f.get("filename") or f.get("name") or f.get("file") for f in files if isinstance(f, dict)}
            expected_wavs.discard(None)

            for lang in ("zh", "en"):
                proc = subprocess.run(
                    [sys.executable, "-m", mod, "--guide", "--lang", lang],
                    cwd=ROOT,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"{mod} --guide --lang {lang} failed: {proc.stderr}")
                self.assertTrue(proc.stdout.strip(), f"{mod} --guide --lang {lang} emitted empty output")
                if lang == "en":
                    self.assertIsNone(
                        CJK_RE.search(proc.stdout),
                        f"{mod} --guide --lang en leaked CJK characters",
                    )
                mentioned = set(re.findall(r"ch\d{2}_[A-Za-z0-9_.-]+\.wav", proc.stdout))
                if mentioned:
                    self.assertEqual(
                        mentioned,
                        expected_wavs,
                        f"{mod} --guide --lang {lang} WAV filenames differ from MANIFEST.json",
                    )

    def test_six_suites_custom_tweak_and_listen_and_negative_guards(self) -> None:
        for ch, flags, bad_flags in CUSTOM_AUDIO_CASES:
            mod = f"codes.chapters.{ch}.examples.generate_{ch}_audio"
            canonical_dir = ROOT / "codes/chapters" / ch / "audio"
            canonical_manifest = canonical_dir / "MANIFEST.json"
            before_digest = hashlib.sha256(canonical_manifest.read_bytes()).hexdigest()

            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / ch
                proc = subprocess.run(
                    [sys.executable, "-m", mod, *flags, "--custom-out", str(out_dir)],
                    cwd=ROOT,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"{ch} --custom-* failed: {proc.stderr}")

                wavs = sorted(out_dir.glob("*.wav"))
                self.assertGreaterEqual(len(wavs), 2, f"{ch}: expected >= 2 custom WAVs")

                pcms = []
                for wav_path in wavs:
                    sr, _, pcm = _read_pcm16_wav(wav_path)
                    self.assertEqual(sr, 16000, f"{ch}/{wav_path.name}: expected 16 kHz")
                    self.assertLess(int(np.max(np.abs(pcm))), 32768, f"{ch}/{wav_path.name}: clipped")
                    pcms.append(pcm)
                self.assertFalse(
                    all(np.array_equal(pcms[0], p) for p in pcms[1:]),
                    f"{ch}: baseline and tweaked WAVs are byte-identical",
                )

                manifest_path = out_dir / "MANIFEST.json"
                self.assertTrue(manifest_path.is_file(), f"{ch}: missing custom MANIFEST.json")
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                _check_no_mos_keys(self, manifest, f"{ch} custom MANIFEST.json")
                entries = manifest.get("files") or manifest.get("clips") or []
                groups: dict[str, set[float]] = {}
                group_counts: dict[str, int] = {}
                for e in entries:
                    if isinstance(e, dict) and e.get("export_gain") is not None:
                        gname = str(e.get("group", "default"))
                        groups.setdefault(gname, set()).add(float(e["export_gain"]))
                        group_counts[gname] = group_counts.get(gname, 0) + 1
                self.assertTrue(groups, f"{ch}: missing export_gain in custom MANIFEST.json")
                for gname, gains in groups.items():
                    self.assertGreaterEqual(group_counts[gname], 2, f"{ch}/{gname}: comparison group needs >= 2 WAVs")
                    self.assertEqual(len(gains), 1, f"{ch}/{gname}: comparison group must share one export_gain, got {gains}")
                for entry in entries:
                    fname = entry.get("filename") or entry.get("name") or entry.get("file")
                    fpath = out_dir / fname
                    self.assertTrue(fpath.is_file(), f"{ch}: missing {fname}")
                    raw = fpath.read_bytes()
                    self.assertEqual(entry.get("bytes"), len(raw), f"{ch}/{fname}: bytes mismatch")
                    self.assertEqual(
                        entry.get("sha256"), hashlib.sha256(raw).hexdigest(), f"{ch}/{fname}: sha256 mismatch"
                    )

                html_path = out_dir / "index.html"
                self.assertTrue(html_path.is_file(), f"{ch}: missing offline index.html")
                html = html_path.read_text(encoding="utf-8")
                self.assertNotIn("http://", html, f"{ch}: external http:// link in offline player")
                self.assertNotIn("https://", html, f"{ch}: external https:// link in offline player")
                self.assertNotIn("autoplay", html.lower(), f"{ch}: autoplay forbidden in offline player")
                self.assertIn("vol-warn", html, f"{ch}: missing .vol-warn safety notice")

                # Negative test 1: out-of-range parameter exits 2 without Traceback
                p_bad = subprocess.run(
                    [sys.executable, "-m", mod, *bad_flags, "--custom-out", str(Path(tmp) / f"{ch}_bad")],
                    cwd=ROOT,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(p_bad.returncode, 2, f"{ch}: out-of-range flag should exit 2")
                self.assertNotIn("Traceback (most recent call last)", p_bad.stdout + p_bad.stderr)

            # Negative test 2: pointing --custom-out at canonical audio/ dir is refused with rc == 2
            p_canon = subprocess.run(
                [sys.executable, "-m", mod, *flags, "--custom-out", str(canonical_dir)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p_canon.returncode, 2, f"{ch}: canonical --custom-out must be refused with rc=2")
            after_digest = hashlib.sha256(canonical_manifest.read_bytes()).hexdigest()
            self.assertEqual(before_digest, after_digest, f"{ch}: canonical MANIFEST.json was modified!")


class TestHB07AndHB05BeginnerGuideParity(unittest.TestCase):
    """Locked H2s, roadmap, rubric, bilingual hygiene, and HTML <ol start='2'> parity."""

    def test_hb07_locked_h2s_roadmap_rubric_and_hygiene(self) -> None:
        if IS_V3_ACTIVE:
            expected_zh = V3_HB07_LOCKED_H2_ZH
            expected_en = V3_HB07_LOCKED_H2_EN
        else:
            readings = json.loads((ROOT / "reports/bilingual_readings.json").read_text(encoding="utf-8"))
            locked = readings["sections"]["codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md"]
            expected_zh = [item["zh"] for item in locked]
            expected_en = [item["en"] for item in locked]

        zh_text = (ROOT / "codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md").read_text(
            encoding="utf-8"
        )
        en_text = (ROOT / "codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md").read_text(
            encoding="utf-8"
        )

        self.assertEqual(_extract_h2s(zh_text), expected_zh)
        self.assertEqual(_extract_h2s(en_text), expected_en)
        en_body = "\n".join(ln for ln in en_text.splitlines() if not ln.startswith("🌐"))
        self.assertIsNone(CJK_RE.search(en_body), "HB-07 EN must contain 0 CJK characters")

        for calque in FORBIDDEN_ZH_CALQUES:
            self.assertNotIn(calque, zh_text, f"HB-07 ZH contains forbidden calque: {calque}")

        ws_entries = [
            "workshops/01_voice_agent_duplex/src/rollback.py",
            "workshops/01_voice_agent_duplex/src/duplex_pipeline.py",
            "workshops/01_voice_agent_duplex/src/run_agent.py",
            "workshops/02_codec_eval_and_redlines/src/run_eval_suite.py",
            "workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py",
            "workshops/04_streaming_edge_and_safety/src/run_edge_gate.py",
        ]
        if IS_V3_ACTIVE:
            ws_entries.extend(
                [
                    "workshops/05_thinker_rl_and_safety/src/packing_and_masking.py",
                    "workshops/05_thinker_rl_and_safety/src/rlvr_and_duplexpo.py",
                    "workshops/05_thinker_rl_and_safety/src/sarsteer_and_redteam.py",
                    "workshops/05_thinker_rl_and_safety/src/run_thinker_rl_safety.py",
                ]
            )
        for label, text in (("HB-07 ZH", zh_text), ("HB-07 EN", en_text)):
            # HB-07 delegates runnable workshop code to standalone workshops/01..05/ source packages
            for ws_rel in ws_entries:
                self.assertIn(ws_rel, text, f"{label} missing workshop entrypoint link {ws_rel}")
                ws_path = ROOT / ws_rel
                self.assertTrue(ws_path.is_file(), f"Missing workshop source file {ws_rel}")
                ast.parse(ws_path.read_text(encoding="utf-8"), filename=ws_rel)
            for line in text.splitlines():
                if line.startswith("|") and line.endswith("|") and "---" not in line:
                    cols = len(line.strip("|").split("|"))
                    self.assertLessEqual(cols, 7, f"{label} table exceeds 7 columns ({cols}): {line[:60]}")

    def test_hb05_locked_h2s_and_rendered_ol_start(self) -> None:
        if IS_V3_ACTIVE:
            expected_zh = V3_HB05_LOCKED_H2_ZH
            expected_en = V3_HB05_LOCKED_H2_EN
        else:
            readings = json.loads((ROOT / "reports/bilingual_readings.json").read_text(encoding="utf-8"))
            locked = readings["sections"]["codes/chapters/ch00/research/05_exercises_audio_and_labs.md"]
            expected_zh = [item["zh"] for item in locked]
            expected_en = [item["en"] for item in locked]
        zh_text = (ROOT / "codes/chapters/ch00/research/05_exercises_audio_and_labs.md").read_text(encoding="utf-8")
        en_text = (ROOT / "codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md").read_text(encoding="utf-8")
        self.assertEqual(_extract_h2s(zh_text), expected_zh)
        self.assertEqual(_extract_h2s(en_text), expected_en)
        en_body = "\n".join(ln for ln in en_text.splitlines() if not ln.startswith("🌐"))
        self.assertIsNone(CJK_RE.search(en_body), "HB-05 EN must contain 0 CJK characters")
        for calque in FORBIDDEN_ZH_CALQUES:
            self.assertNotIn(calque, zh_text, f"HB-05 ZH contains forbidden calque: {calque}")

        # Verify site rendering does not produce split <ol start="2"> lists
        from scripts import build_site

        for label, text in (("HB-05 ZH", zh_text), ("HB-05 EN", en_text)):
            html = build_site.render_markdown(text) if hasattr(build_site, "render_markdown") else ""
            if html:
                self.assertNotIn('<ol start="2">', html, f"{label} rendered split <ol start='2'>")


if __name__ == "__main__":
    unittest.main()
