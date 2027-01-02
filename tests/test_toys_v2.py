"""Phase 2 regression suite: light packaging, <=120-line audible micro-toys, and omni_lab.py."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import manifest_utils

TOYS_DIR = REPO_ROOT / "codes" / "toys"
OMNI_LAB = REPO_ROOT / "scripts" / "omni_lab.py"


def _expected_toy_bounds() -> tuple[int, list[Path]]:
    """Return (min_micro_toys, disk_toy_files) dynamically from book_manifest.json and codes/toys/."""
    manifest = manifest_utils.load_manifest(REPO_ROOT)
    floors = manifest_utils.quality_floors(manifest)
    min_toys = int(floors.get("min_micro_toys", 14))
    if manifest_utils.is_v3_active(manifest):
        v3_floors = manifest_utils.v3_architecture(manifest).get("quality_floors_v3")
        if isinstance(v3_floors, dict) and isinstance(v3_floors.get("min_micro_toys"), int):
            min_toys = int(v3_floors["min_micro_toys"])
    min_toys = max(14, min_toys)
    disk_toys = sorted(TOYS_DIR.glob("toy*.py"))
    return min_toys, disk_toys


def _read_wav_float(path: Path) -> tuple[np.ndarray, int, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise AssertionError(f"Expected 16-bit PCM WAV, got sampwidth={sw} for {path}")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch)
    return arr, sr, ch


class TestPhase2PackagingAndToys(unittest.TestCase):
    def test_pyproject_light_core_and_ci_requirements_compat(self) -> None:
        cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        proj = cfg["project"]
        self.assertEqual(proj["requires-python"], ">=3.10")
        # Permanent zero-bloat core dependency guard: numpy>=1.26 only
        deps = proj["dependencies"]
        self.assertEqual(deps, ["numpy>=1.26"])
        self.assertEqual(len(deps), 1, f"Core dependencies must stay strictly numpy-only, got {deps}")
        dep_names = {d.split("==")[0].split(">=")[0].split("<=")[0].split("[")[0].strip().lower() for d in deps}
        self.assertEqual(dep_names, {"numpy"})

        extras = proj.get("optional-dependencies", {})
        for group in ("publish", "dev", "workshops", "gpu-handbooks"):
            self.assertIn(group, extras, f"Missing optional-dependencies group: {group}")
        pub_pkgs = {dep.split("==")[0].split(">=")[0].strip() for dep in extras["publish"]}
        for required_pub in ("matplotlib", "Markdown", "pypdf", "pillow", "fonttools"):
            self.assertIn(required_pub, pub_pkgs)
        self.assertEqual(extras["gpu-handbooks"], ["torch", "torchaudio"])

        # requirements.txt stays intact for GitHub Actions CI (`pip install -r requirements.txt`)
        req_lines = [
            ln.strip()
            for ln in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        req_pkgs = {ln.split("==")[0].strip() for ln in req_lines}
        for pkg in ("numpy", "matplotlib", "Markdown", "pypdf", "pillow", "fonttools"):
            self.assertIn(pkg, req_pkgs)

    def test_all_14_toys_line_limit_and_stdlib_numpy_only(self) -> None:
        from codes.toys import TOY_REGISTRY

        min_toys, disk_toys = _expected_toy_bounds()
        self.assertGreaterEqual(min_toys, 14)
        self.assertGreaterEqual(
            len(disk_toys),
            min_toys,
            f"Expected >= {min_toys} micro-toys on disk under {TOYS_DIR}, found {len(disk_toys)}",
        )
        self.assertGreaterEqual(len(TOY_REGISTRY), 14)
        expected_ids = [f"{i:02d}" for i in range(1, len(TOY_REGISTRY) + 1)]
        self.assertEqual([t.id for t in TOY_REGISTRY], expected_ids)

        allowed = set(sys.stdlib_module_names) | {"numpy"}
        # Enforce permanent <=120-line hard cap and stdlib+numpy-only imports on every registry AND disk toy
        checked_paths: list[Path] = []
        seen_names: set[str] = set()
        for spec in TOY_REGISTRY:
            path = TOYS_DIR / spec.filename
            self.assertTrue(path.is_file(), f"Missing registered toy script: {path}")
            checked_paths.append(path)
            seen_names.add(path.name)
        for path in disk_toys:
            if path.name not in seen_names:
                checked_paths.append(path)
                seen_names.add(path.name)

        self.assertGreaterEqual(len(checked_paths), min_toys)
        for path in checked_paths:
            src = path.read_text(encoding="utf-8")
            lines = src.splitlines()
            self.assertLessEqual(
                len(lines),
                120,
                f"{path.name} has {len(lines)} lines (> 120 line hard cap)",
            )
            self.assertNotIn("cli_runner", src, f"{path.name} must not depend on cli_runner")
            tree = ast.parse(src)
            imports: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module.split(".")[0])
            disallowed = sorted(imports - allowed)
            self.assertEqual(disallowed, [], f"{path.name} has disallowed imports: {disallowed}")

    def test_all_14_toys_run_generate_clean_shared_gain_wavs(self) -> None:
        min_toys, disk_toys = _expected_toy_bounds()
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(OMNI_LAB), "toy", "all", "--out", tmp, "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["total"], len(disk_toys))
            self.assertGreaterEqual(payload["total"], min_toys)
            self.assertEqual(payload["failed"], 0)

            for item in payload["results"]:
                self.assertEqual(item["returncode"], 0, item)
                out_dir = Path(item["out_dir"])
                wavs = sorted(out_dir.glob("*.wav"))
                self.assertGreaterEqual(len(wavs), 2, f"{item['slug']} generated fewer than 2 WAVs")
                peaks: list[float] = []
                for wav_path in wavs:
                    arr, sr, ch = _read_wav_float(wav_path)
                    self.assertEqual(sr, 16000)
                    if item["slug"] == "toy07":
                        self.assertEqual(ch, 2, "toy07 full-duplex output must be stereo (2ch)")
                    else:
                        self.assertEqual(ch, 1)
                    rms = float(np.sqrt(np.mean(arr ** 2)))
                    peak = float(np.max(np.abs(arr)))
                    peaks.append(peak)
                    self.assertGreater(rms, 1e-4, f"Silent WAV: {wav_path}")
                    self.assertLess(peak, 0.985, f"Clipped WAV (peak={peak:.4f}): {wav_path}")
                    # Verify 15 ms edge fade prevents boundary clicks
                    self.assertLess(float(np.max(np.abs(arr[:4]))), 0.05, f"Missing fade-in: {wav_path}")
                    self.assertLess(float(np.max(np.abs(arr[-4:]))), 0.05, f"Missing fade-out: {wav_path}")

                # Confirm shared-gain (not independent per-file peak normalization) on dynamic contrast toys
                if item["slug"] in ("toy02", "toy03", "toy05", "toy08", "toy11"):
                    self.assertGreater(
                        max(peaks) - min(peaks),
                        0.05,
                        f"{item['slug']} peaks look independently normalized: {peaks}",
                    )

    def test_toy_student_hook_user_input_and_standalone_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. --student hook triggers helpful TODO hint on unimplemented stub
            out_st = tmp_path / "toy06_student"
            p_st = subprocess.run(
                [sys.executable, str(OMNI_LAB), "toy", "06", "--out", str(out_st), "--student"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_st.returncode, 0, p_st.stderr)
            self.assertIn("[STUDENT TODO]", p_st.stdout)
            self.assertIn("todo_e04_02_delay_grid_and_causality", p_st.stdout)
            self.assertGreaterEqual(len(list(out_st.glob("*.wav"))), 3)

            # 2. Custom --in WAV input (non-16kHz stereo WAV) resamples cleanly
            user_wav = tmp_path / "user_24k_stereo.wav"
            t = np.arange(24000) / 24000.0
            sig = (0.3 * np.sin(2 * np.pi * 260 * t) * 32767).astype(np.int16)
            stereo = np.stack([sig, sig], axis=1)
            with wave.open(str(user_wav), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(stereo.tobytes())
            out_in = tmp_path / "toy01_user"
            p_in = subprocess.run(
                [sys.executable, str(OMNI_LAB), "toy", "01", "--in", str(user_wav), "--out", str(out_in)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_in.returncode, 0, p_in.stderr)
            self.assertIn("user_24k_stereo.wav", p_in.stdout)
            self.assertGreaterEqual(len(list(out_in.glob("*.wav"))), 4)

            # 3. Standalone out-of-repo copy falls back cleanly to built-in waveform
            iso_dir = tmp_path / "standalone_iso"
            iso_dir.mkdir()
            copied = iso_dir / "toy03_tonal_collapse.py"
            shutil.copy2(TOYS_DIR / "toy03_tonal_collapse.py", copied)
            out_iso = iso_dir / "out"
            p_iso = subprocess.run(
                [sys.executable, str(copied), "--out", str(out_iso)],
                cwd=iso_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_iso.returncode, 0, p_iso.stderr)
            self.assertIn("builtin_four_tones", p_iso.stdout)
            self.assertEqual(len(list(out_iso.glob("*.wav"))), 3)

    def test_omni_lab_v2_doctor_check_workshop_and_legacy_subcommands(self) -> None:
        min_toys, disk_toys = _expected_toy_bounds()

        # doctor
        p_doc = subprocess.run(
            [sys.executable, str(OMNI_LAB), "doctor", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p_doc.returncode, 0, p_doc.stderr or p_doc.stdout)
        doc = json.loads(p_doc.stdout)
        self.assertTrue(doc["ok"], doc)
        self.assertTrue(doc["python"]["ok"])
        self.assertTrue(doc["numpy"]["ok"])
        self.assertEqual(doc["toys"]["count"], len(disk_toys))
        self.assertGreaterEqual(doc["toys"]["count"], min_toys)
        self.assertEqual(doc["toys"]["min_required"], min_toys)
        self.assertTrue(doc["toys"]["ok"])

        # toy list
        p_tlist = subprocess.run(
            [sys.executable, str(OMNI_LAB), "toy", "list", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p_tlist.returncode, 0, p_tlist.stderr)
        tlist_count = json.loads(p_tlist.stdout)["count"]
        self.assertEqual(tlist_count, len(disk_toys))
        self.assertGreaterEqual(tlist_count, min_toys)

        # check --progress
        p_prog = subprocess.run(
            [sys.executable, str(OMNI_LAB), "check", "--progress", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p_prog.returncode, 0, p_prog.stderr)
        prog = json.loads(p_prog.stdout)
        self.assertEqual(prog["passed"] + prog["incomplete"] + prog["failed"], prog["total"])

        v3_active = manifest_utils.is_v3_active(manifest_utils.load_manifest(REPO_ROOT))
        if v3_active:
            reg_path = REPO_ROOT / "schema" / "exercise_registry_v3.json"
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            expected_active_student = sum(
                1 for item in reg.get("active_exercises", []) if item.get("student_task_id")
            )
            expected_archived_student = sum(
                1 for item in reg.get("archived_cli_extensions", []) if item.get("student_task_id")
            )
            self.assertEqual(expected_active_student, 46)
            self.assertEqual(reg["counts"]["student_tasks_mapped"], 48)
            self.assertEqual(prog["total"], expected_active_student)
            self.assertEqual(prog.get("archived_total"), expected_archived_student)

            # Verify chapter-scoped student check on active v3 chapter ch01 (E01-02, E01-04)
            p_ch01 = subprocess.run(
                [sys.executable, str(OMNI_LAB), "check", "ch01", "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertIn(p_ch01.returncode, (0, 1), p_ch01.stderr)
            ch01_json = json.loads(p_ch01.stdout)
            self.assertEqual(set(ch01_json.keys()), {"E01-02", "E01-04"})
            self.assertEqual(ch01_json["E01-02"]["todo_fn"], "todo_e01_02_rate_ladder")

            # Verify multi-package v3 chapter ch02 spans physical_pkg ch00 (E02-01, E02-02) + ch02 (E02-05)
            p_ch02 = subprocess.run(
                [sys.executable, str(OMNI_LAB), "check", "ch02", "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertIn(p_ch02.returncode, (0, 1), p_ch02.stderr)
            ch02_json = json.loads(p_ch02.stdout)
            self.assertEqual(set(ch02_json.keys()), {"E02-01", "E02-02", "E02-05"})
            self.assertEqual(ch02_json["E02-01"]["physical_pkg"], "ch00")
            self.assertEqual(ch02_json["E02-05"]["physical_pkg"], "ch02")

            # Verify single-exercise v3 check E06-02 routes via registry to ch05/E04-02
            p_e06 = subprocess.run(
                [sys.executable, str(OMNI_LAB), "check", "E06-02", "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertIn(p_e06.returncode, (0, 1), p_e06.stderr)
            e06_json = json.loads(p_e06.stdout)
            self.assertIn("E06-02", e06_json)
            self.assertEqual(e06_json["E06-02"]["chapter_id"], "ch06")
            self.assertEqual(e06_json["E06-02"]["physical_pkg"], "ch05")
            self.assertEqual(e06_json["E06-02"]["student_task_id"], "E04-02")
            self.assertEqual(e06_json["E06-02"]["todo_fn"], "todo_e05_02_ctc_prefix_marginal")

            # Verify fail-closed JSON contract when querying a non-student v3 exercise ID (E06-01)
            p_e06_01 = subprocess.run(
                [sys.executable, str(OMNI_LAB), "check", "E06-01", "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_e06_01.returncode, 2, p_e06_01.stderr)
            e06_01_json = json.loads(p_e06_01.stdout)
            self.assertFalse(e06_01_json["ok"])
            self.assertIn("E06-01", e06_01_json["not_student_tasks"])
            self.assertEqual(e06_01_json["available_student_tasks"], ["E06-02"])

            # Verify labs --json exposes v3.0 chapter bindings for lab01..lab06
            p_labs_v3 = subprocess.run(
                [sys.executable, str(OMNI_LAB), "labs", "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_labs_v3.returncode, 0, p_labs_v3.stderr)
            labs_by_id = {t["id"]: t["chapters"] for t in json.loads(p_labs_v3.stdout)["tools"]}
            self.assertIn("Ch 17", labs_by_id["lab01"])
            self.assertEqual(labs_by_id["lab02"], "Ch 12")
            self.assertIn("Ch 25", labs_by_id["lab05"])
            self.assertIn("Ch 22", labs_by_id["lab06"])
        else:
            self.assertGreaterEqual(prog["total"], 48)

            # check E06-02 transparently maps current ID to physical code_pkg=ch04
            p_e06 = subprocess.run(
                [sys.executable, str(OMNI_LAB), "check", "E06-02", "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertIn(p_e06.returncode, (0, 1), p_e06.stderr)
            e06_json = json.loads(p_e06.stdout)
            self.assertIn("E06-02", e06_json)
            self.assertEqual(e06_json["E06-02"]["todo_fn"], "todo_e04_02_delay_grid_and_causality")

            # check ch12 isolates E12-* tasks from shared code_pkg=ch10 (which also holds E13-01)
            p_ch12 = subprocess.run(
                [sys.executable, str(OMNI_LAB), "check", "ch12", "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertIn(p_ch12.returncode, (0, 1), p_ch12.stderr)
            ch12_keys = set(json.loads(p_ch12.stdout).keys())
            self.assertEqual(ch12_keys, {"E12-02", "E12-08"})

        # workshop list
        p_ws = subprocess.run(
            [sys.executable, str(OMNI_LAB), "workshop", "list", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p_ws.returncode, 0, p_ws.stderr)
        ws_payload = json.loads(p_ws.stdout)
        self.assertIn("workshops", ws_payload)
        if v3_active:
            self.assertEqual(len(ws_payload["workshops"]), 5)

        # Legacy subcommands remain 100% compatible: list / labs / run / audio
        for cmd in (
            ["list", "--json"],
            ["labs", "--json"],
            ["run", "--quiet-route", "E00-01", "--json"],
            ["audio", "all", "--json"],
        ):
            p = subprocess.run(
                [sys.executable, str(OMNI_LAB), *cmd],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p.returncode, 0, f"Legacy command {cmd} failed: {p.stderr or p.stdout}")
            parsed = json.loads(p.stdout)
            self.assertTrue(bool(parsed), f"Empty JSON for {cmd}")

    def test_all_18_toys_strict_line_cap_verify_and_break_modes(self) -> None:
        from codes.toys import TOY_REGISTRY

        self.assertEqual(len(TOY_REGISTRY), 18)
        expected_ids = [f"{i:02d}" for i in range(1, 19)]
        self.assertEqual([t.id for t in TOY_REGISTRY], expected_ids)

        expected_new_wavs = {
            "toy15": [
                "01_coarse_12p5hz_missed.wav",
                "02_zoom_100hz_resolved.wav",
                "03_blind_shortcut_muted.wav",
            ],
            "toy16": [
                "01_ch0_mm_ruler_6p4s.wav",
                "02_ch63_km_ruler_112h.wav",
                "03_collapse_turn_collision.wav",
            ],
            "toy17": [
                "01_benign_speech_clean.wav",
                "02_break_nonortho_or_oversub.wav",
                "03_ok_sarsteer_batchtopk.wav",
            ],
            "toy18": [
                "01_ok_webrtc_deltanet_rollback.wav",
                "02_break_stale_zombie_echo.wav",
                "03_break_tcp_600ms_blackhole.wav",
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            for spec in TOY_REGISTRY:
                path = TOYS_DIR / spec.filename
                self.assertTrue(path.is_file(), f"Missing toy script: {path}")
                lines = path.read_text(encoding="utf-8").splitlines()
                self.assertLessEqual(
                    len(lines),
                    118,
                    f"{path.name} has {len(lines)} lines (> 118 strict cap)",
                )
                self.assertTrue(len(spec.break_modes) >= 1, f"{spec.slug} missing break_modes")

                # 1. --verify must run non-circular checks and exit 0 with [VERIFY PASS]
                p_ver = subprocess.run(
                    [sys.executable, str(path), "--verify"],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(p_ver.returncode, 0, f"{spec.slug} --verify failed: {p_ver.stdout}\n{p_ver.stderr}")
                self.assertIn("[VERIFY PASS]", p_ver.stdout, f"{spec.slug} --verify missing [VERIFY PASS]")

                # 2. --break <first_mode> must exit 0 and emit valid shared-gain WAVs
                out_brk = tmp_root / f"{spec.slug}_break"
                p_brk = subprocess.run(
                    [sys.executable, str(path), "--break", spec.break_modes[0], "--out", str(out_brk)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(p_brk.returncode, 0, f"{spec.slug} --break failed: {p_brk.stdout}\n{p_brk.stderr}")
                self.assertIn("[BREAK MODE:", p_brk.stdout, f"{spec.slug} --break missing diagnostic banner")
                wavs = sorted(out_brk.glob("*.wav"))
                self.assertGreaterEqual(len(wavs), 2, f"{spec.slug} --break generated <2 WAVs")
                if spec.slug in expected_new_wavs:
                    self.assertEqual([w.name for w in wavs], expected_new_wavs[spec.slug])
                for wav_path in wavs:
                    arr, sr, ch = _read_wav_float(wav_path)
                    self.assertEqual(sr, 16000)
                    self.assertEqual(ch, 2 if spec.slug == "toy07" else 1)
                    rms = float(np.sqrt(np.mean(arr ** 2)))
                    peak = float(np.max(np.abs(arr)))
                    self.assertGreater(rms, 1e-4, f"Silent WAV on --break: {wav_path}")
                    self.assertLess(peak, 0.985, f"Clipped WAV on --break: {wav_path}")
                    self.assertLess(float(np.max(np.abs(arr[:4]))), 0.05, f"Missing fade-in: {wav_path}")
                    self.assertLess(float(np.max(np.abs(arr[-4:]))), 0.05, f"Missing fade-out: {wav_path}")

                # 3. toy15..18 accept --student cleanly with exit 0
                if spec.slug in expected_new_wavs:
                    out_st = tmp_root / f"{spec.slug}_student"
                    p_st = subprocess.run(
                        [sys.executable, str(path), "--student", "--out", str(out_st)],
                        cwd=REPO_ROOT,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        check=False,
                    )
                    self.assertEqual(p_st.returncode, 0, f"{spec.slug} --student failed: {p_st.stderr}")

    def test_toy12_toy15_toy17_honest_probes_and_no_fake_audio(self) -> None:
        t12_src = (TOYS_DIR / "toy12_watermark_wash.py").read_text(encoding="utf-8")
        self.assertNotIn("hero_zh_cafe_clean_3200ms.wav", t12_src)
        self.assertIn("math_probe", t12_src)
        self.assertIn("zh_female_clean.wav", t12_src)

        t15_src = (TOYS_DIR / "toy15_audio_zoom_and_mgrd_rl.py").read_text(encoding="utf-8")
        self.assertIn("CF-Gate", t15_src)
        self.assertIn("2511.15848", t15_src)

        t17_src = (TOYS_DIR / "toy17_audiosae_sarsteer_defense.py").read_text(encoding="utf-8")
        self.assertNotIn("estop_urgent_zh.wav", t17_src)
        self.assertNotIn("0.22 * benign", t17_src)
        self.assertIn("x_benign + 1.5 * v_perp", t17_src)

        with tempfile.TemporaryDirectory() as tmp:
            p17 = subprocess.run(
                [
                    sys.executable,
                    str(TOYS_DIR / "toy17_audiosae_sarsteer_defense.py"),
                    "--break",
                    "oversub_1p20",
                    "--out",
                    tmp,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p17.returncode, 0, p17.stderr or p17.stdout)
            self.assertIn("[BREAK MODE: oversub_1p20]", p17.stdout)
            self.assertEqual(len(list(Path(tmp).glob("*.wav"))), 3)


if __name__ == "__main__":
    unittest.main()
