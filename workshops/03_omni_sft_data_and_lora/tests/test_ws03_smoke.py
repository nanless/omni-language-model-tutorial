"""Smoke tests for Workshop 3 (compatible with both unittest and pytest)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from ws03.curate_audio_pipeline import run_real_directory_curation  # noqa: E402
from ws03.resolve_and_stitch import (  # noqa: E402
    resolve_swift_checkpoint,
    resolve_v0_checkpoint,
    run_offline_resolve_and_stitch_demo,
    verify_stitched_omni_dir,
)
from ws03.run_sft_workflow import run_cpu_offline  # noqa: E402
from ws03.tiny_projector_replay import run_replay_ablation  # noqa: E402


class TestWorkshop03OmniSftDataAndLora(unittest.TestCase):
    def test_real_wav_curation_pipeline_blocks_all_four_faults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = run_real_directory_curation(Path(tmp) / "curated.jsonl")
            stats = res["curation_stats"]
            self.assertGreaterEqual(res["real_wavs_scanned"], 8)
            self.assertGreaterEqual(stats["kept"], 5)
            self.assertEqual(stats["eval_leak"], 1)
            self.assertEqual(stats["dup"], 1)
            self.assertEqual(stats["license"], 1)
            self.assertGreaterEqual(stats["quality"], 1)
            self.assertEqual(res["recall_probe"], {"actual": 2, "missed": [1]})

    def test_tiny_projector_replay_0pct_forgets_50pct_retains(self) -> None:
        report = run_replay_ablation(seed=2026)
        self.assertTrue(report["reproduced_forgetting_vs_retention"])
        self.assertLess(report["elapsed_ms"], 2000.0)
        self.assertFalse(report["stage2_no_replay_rho0"]["passes_1_5pp_gate"])
        self.assertTrue(report["stage2_replay_rho50"]["passes_1_5pp_gate"])
        self.assertGreater(
            report["stage2_no_replay_rho0"]["text_drop_pp"],
            report["stage2_replay_rho50"]["text_drop_pp"],
        )

    def test_resolve_v0_checkpoint_and_stitch_talker_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res = run_offline_resolve_and_stitch_demo(tmp_path)
            self.assertTrue(res["passed"])
            self.assertFalse(res["pre_stitch_thinker_only_check"]["valid"])
            self.assertTrue(res["post_stitch_report"]["verification"]["valid"])
            # Delete a stitched shard and ensure fail-closed detection catches it
            stitched = Path(res["post_stitch_report"]["stitched_dir"])
            for shard in stitched.glob("audio_*.safetensors"):
                shard.unlink()
            broken = verify_stitched_omni_dir(stitched, require_audio_towers=True)
            self.assertFalse(broken["valid"])

    def test_resolve_checkpoint_windows_fallback_pointer_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stage1_out = Path(tmp) / "output" / "stage1_aligner"
            vdir = stage1_out / "v0-20261226-101500"
            (vdir / "checkpoint-100").mkdir(parents=True, exist_ok=True)
            ckpt_250 = vdir / "checkpoint-250"
            ckpt_250.mkdir(parents=True, exist_ok=True)
            (vdir / "trainer_state.json").write_text(
                json.dumps({"best_model_checkpoint": "checkpoint-250", "global_step": 250}),
                encoding="utf-8",
            )

            with mock.patch.object(Path, "symlink_to", side_effect=OSError("WinError 1314 privilege not held")):
                resolved = resolve_swift_checkpoint(stage1_out, create_symlink=True)

            self.assertEqual(resolved["link_mode"], "pointer_file")
            self.assertIsNone(resolved["symlink"])
            pointer = stage1_out / "checkpoint-best.txt"
            self.assertTrue(pointer.is_file())
            self.assertEqual(resolved["pointer_file"], str(pointer))
            self.assertEqual(resolve_v0_checkpoint(stage1_out), ckpt_250.resolve())

    def test_yaml_configs_exist_and_cli_cpu_offline(self) -> None:
        cfg_dir = REPO_ROOT / "workshops" / "03_omni_sft_data_and_lora" / "configs"
        stage1_cfg = cfg_dir / "stage1_aligner.yaml"
        stage2_cfg = cfg_dir / "stage2_bilingual_lora.yaml"
        self.assertTrue(stage1_cfg.is_file())
        self.assertTrue(stage2_cfg.is_file())

        stage2_text = stage2_cfg.read_text(encoding="utf-8")
        self.assertIn("model: output/stage1_aligner/checkpoint-best", stage2_text)
        self.assertIn("tuner_type: lora", stage2_text)
        self.assertIn("data/commercial_text_replay_500.jsonl", stage2_text)
        self.assertIn("freeze_aligner: false", stage2_text)
        self.assertIn("output_dir: output/qwen25_omni_bilingual_lora", stage2_text)

        with tempfile.TemporaryDirectory() as tmp:
            report = run_cpu_offline(Path(tmp))
            self.assertTrue(report["overall_passed"])


if __name__ == "__main__":
    unittest.main()
