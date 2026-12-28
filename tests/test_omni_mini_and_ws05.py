"""Regression suite for codes/omni_mini (6-station relay), ws02 extensions, ws05, and omni_lab upgrades."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import omni_lab

OMNI_MINI_DIR = REPO_ROOT / "codes" / "omni_mini"
OMNI_LAB = REPO_ROOT / "scripts" / "omni_lab.py"


class TestOmniMiniAndWorkshop05(unittest.TestCase):
    def test_omni_mini_six_stations_line_budget_and_stdlib_numpy_only(self) -> None:
        expected = [
            "s01_listen_clear.py",
            "s02_understand_and_zoom.py",
            "s03_duplex_and_rollback.py",
            "s04_train_without_blindness.py",
            "s05_safety_guardrails.py",
            "s06_eval_graduation_gate.py",
        ]
        allowed = set(sys.stdlib_module_names) | {"numpy", "codes"}
        total_lines = 0
        for fname in expected:
            path = OMNI_MINI_DIR / fname
            self.assertTrue(path.is_file(), f"Missing omni_mini station: {path}")
            src = path.read_text(encoding="utf-8")
            total_lines += len(src.splitlines())
            tree = ast.parse(src, filename=fname)
            imports: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module.split(".")[0])
            self.assertEqual(sorted(imports - allowed), [], f"Disallowed imports in {fname}: {imports - allowed}")

        self.assertLess(
            total_lines,
            350,
            f"codes/omni_mini s01..s06 total lines must be < 350, got {total_lines}",
        )

    def test_omni_mini_stateful_relay_and_fail_closed_graduation(self) -> None:
        from codes.omni_mini import run_journey
        from codes.omni_mini.s06_eval_graduation_gate import run_station as run_s06

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            res = run_journey(out)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["passed"], res)
            self.assertEqual(res["executed_stations"], ["S01", "S02", "S03", "S04", "S05", "S06"])

            for artifact in (
                "s01_clean.wav",
                "s01_state.json",
                "s02_state.json",
                "s03_duplex_stereo.wav",
                "s03_state.json",
                "s04_state.json",
                "s05_watermarked.wav",
                "s05_state.json",
                "omni_mini_graduation_report.json",
            ):
                p = out / artifact
                self.assertTrue(p.is_file() and p.stat().st_size > 0, f"Missing artifact: {artifact}")

            # Tamper with S05 watermark BER (degraded) -> S06 must fail-closed & CLI exits non-zero
            s05_path = out / "s05_state.json"
            s05 = json.loads(s05_path.read_text(encoding="utf-8"))
            s05["watermark_ber"] = 0.45
            s05_path.write_text(json.dumps(s05, indent=2), encoding="utf-8")

            degraded = run_s06(out)
            self.assertFalse(degraded["passed"])
            self.assertIn("s05_sarsteer_wm_tdcf", degraded["failed_checks"])

            proc = subprocess.run(
                [sys.executable, str(OMNI_MINI_DIR / "s06_eval_graduation_gate.py"), "--out", str(out)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)

    def test_omni_lab_preserves_exact_8_subcommands_and_toy_passthrough(self) -> None:
        parser = omni_lab.build_parser()
        sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
        self.assertEqual(len(sub_actions), 1)
        self.assertEqual(
            list(sub_actions[0].choices.keys()),
            ["list", "labs", "run", "audio", "doctor", "toy", "check", "workshop"],
        )

        # Verify --break [MODE] and --verify parsing & forwarding without touching real toy scripts
        ns_flag = parser.parse_args(["toy", "01", "--break", "--verify"])
        self.assertEqual(omni_lab._toy_forwarded_flags(ns_flag), ["--break", "--verify"])

        ns_mode = parser.parse_args(["toy", "01", "--break", "aliasing", "--verify"])
        self.assertEqual(omni_lab._toy_forwarded_flags(ns_mode), ["--break", "aliasing", "--verify"])

        captured_cmds: list[list[str]] = []

        def _fake_run(cmd, **_kwargs):
            captured_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.object(omni_lab.subprocess, "run", side_effect=_fake_run):
            rc = omni_lab._cmd_toy(ns_mode)
        self.assertEqual(rc, 0)
        self.assertEqual(len(captured_cmds), 1)
        self.assertIn("--break", captured_cmds[0])
        self.assertIn("aliasing", captured_cmds[0])
        self.assertIn("--verify", captured_cmds[0])

    def test_omni_lab_workshop_journey_cli_and_station_filter(self) -> None:
        # 1. Default journey --json keeps backwards-compatible fields & detects omni_mini + 5 workshops
        p_meta = subprocess.run(
            [sys.executable, str(OMNI_LAB), "workshop", "journey", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p_meta.returncode, 0, p_meta.stderr or p_meta.stdout)
        meta = json.loads(p_meta.stdout)
        self.assertTrue(meta["ok"])
        self.assertEqual(meta["mode"], "omni_mini+workshops")
        self.assertTrue(meta["omni_mini_ready"])
        self.assertEqual(meta["workshop_count"], 5)
        self.assertEqual(meta["station_count"], 11)
        self.assertNotIn("execution", meta)

        # 2. --run --out DIR --json runs full 6-station relay end-to-end
        with tempfile.TemporaryDirectory() as tmp:
            out_full = Path(tmp) / "full"
            p_run = subprocess.run(
                [sys.executable, str(OMNI_LAB), "workshop", "journey", "--run", "--out", str(out_full), "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_run.returncode, 0, p_run.stderr or p_run.stdout)
            ran = json.loads(p_run.stdout)
            self.assertTrue(ran["ok"])
            self.assertTrue(ran["execution"]["passed"])
            self.assertEqual(ran["execution"]["executed_stations"], ["S01", "S02", "S03", "S04", "S05", "S06"])
            self.assertTrue((out_full / "omni_mini_graduation_report.json").is_file())

            # 3. --station S01..S03 --out DIR --json runs subset cleanly
            out_sub = Path(tmp) / "sub"
            p_sub = subprocess.run(
                [
                    sys.executable,
                    str(OMNI_LAB),
                    "workshop",
                    "journey",
                    "--station",
                    "S01..S03",
                    "--out",
                    str(out_sub),
                    "--json",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_sub.returncode, 0, p_sub.stderr or p_sub.stdout)
            sub_res = json.loads(p_sub.stdout)
            self.assertTrue(sub_res["ok"])
            self.assertEqual(sub_res["execution"]["executed_stations"], ["S01", "S02", "S03"])
            self.assertTrue((out_sub / "s03_duplex_stereo.wav").is_file())

    def test_workshops_total_28_smoke_tests_and_ws05_alias(self) -> None:
        import workshops.conftest as wconf

        self.assertIn("ws05", wconf._WORKSHOP_ALIASES)
        self.assertEqual(wconf._WORKSHOP_ALIASES["ws05"], "05_thinker_rl_and_safety")

        suite = unittest.defaultTestLoader.discover(str(REPO_ROOT / "workshops"), pattern="test_*.py")
        self.assertEqual(suite.countTestCases(), 28)

        # Workshop 5 CLI exits 0 offline
        p_ws05 = subprocess.run(
            [sys.executable, str(OMNI_LAB), "workshop", "run", "ws05", "--mode", "cpu-offline"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p_ws05.returncode, 0, p_ws05.stderr or p_ws05.stdout)
        rep = json.loads(p_ws05.stdout)
        self.assertTrue(rep["overall_passed"])


if __name__ == "__main__":
    unittest.main()
