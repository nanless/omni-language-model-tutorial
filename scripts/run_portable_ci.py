#!/usr/bin/env python3
"""Cross-platform portable CI entrypoint for omni-language-model-tutorial."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent


def run_step(label: str, cmd: list[str]) -> None:
    t0 = time.monotonic()
    print(f"\n>>> [{label}] {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=ROOT)
    dt = time.monotonic() - t0
    if res.returncode != 0:
        raise SystemExit(f"CI step failed ({res.returncode}): {label}")
    print(f"<<< [{label}] OK ({dt:.2f}s)")


def main() -> int:
    py = sys.executable
    t_all = time.monotonic()
    run_step("Chapter Anchors", [py, "scripts/chapter_anchors.py", "--check"])
    run_step("Bilingual Language Bars", [py, "scripts/language_bars.py", "--check"])
    run_step("Style Lint ZH (Strict)", [py, "scripts/style_lint.py", "--strict", "chapters", "codes/chapters/ch00/research"])
    run_step("Style Lint EN (Strict)", [py, "scripts/style_lint.py", "--strict", "--en", "chapters_en", "codes/chapters/ch00/research_en"])
    run_step("Quickstart Demo", [py, "-m", "codes.chapters.ch00.quickstart_demo"])
    run_step("Ch 00 Exercises", [py, "-m", "codes.chapters.ch00.chapter00_exercises"])

    # Run all authored chapter experiment scripts and audio manifest verifiers
    chapters_root = ROOT / "codes" / "chapters"
    for exp_script in sorted(chapters_root.glob("ch*/chapter*_experiments.py")):
        mod = ".".join(exp_script.relative_to(ROOT).with_suffix("").parts)
        run_step(f"Experiments {exp_script.parent.name}", [py, "-m", mod])
    for apx_script in sorted(chapters_root.glob("appendix_*/verify_*.py")):
        mod = ".".join(apx_script.relative_to(ROOT).with_suffix("").parts)
        run_step(f"Appendix {apx_script.parent.name}", [py, "-m", mod])
    for aud_script in sorted(chapters_root.glob("ch*/examples/generate_ch*_audio.py")):
        mod = ".".join(aud_script.relative_to(ROOT).with_suffix("").parts)
        run_step(f"Audio Manifest {aud_script.parents[1].name}", [py, "-m", mod, "--check"])

    run_step("Unit Tests", [py, "-m", "unittest", "discover", "-s", "tests", "-v"])
    run_step("Publication Quality Gate (ZH)", [py, "scripts/quality_check.py"])
    run_step("Publication Quality Gate (EN)", [py, "scripts/quality_check_en.py"])
    print(f"\n=== ALL PORTABLE CI GATES PASSED ({time.monotonic() - t_all:.2f}s) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
