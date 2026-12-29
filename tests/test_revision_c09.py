"""Distinct shard and clip denominators, and independent funnel checkpoints."""
from pathlib import Path
import unittest

import numpy as np

from codes.chapters.ch09.chapter09_experiments import _run_e09_04
from codes.chapters.ch09.core.data_pretraining import recursive_model_collapse_evolution
from codes.chapters.ch10.core.data_curriculum_mixer import emilia_quality_funnel_sim, emilia_threshold_sweep


class Chapter9Checks(unittest.TestCase):
    def test_sources(self):
        result = _run_e09_04()
        for key, n, denominator, kept in [
            ("exercise_six_sources", 6, 128522.3, 960 + 108.3*.78),
            ("extension_five_sources", 5, 741000, 49400 + 44144 + 2490),
        ]:
            row = result[key]
            self.assertEqual(len(row["source_hours"]), n)
            self.assertAlmostEqual(sum(row["source_hours"].values()), denominator)
            self.assertAlmostEqual(sum(row["retained_hours"].values()), kept)
            self.assertAlmostEqual(row["commercial_clean_hours_after_filter"], kept)
            self.assertAlmostEqual(row["clean_hour_fraction"], kept/denominator)
        clips = result["separate_six_clips"]
        self.assertEqual(len(clips["toy_lsh_hits"]), 6)
        self.assertEqual(sum(clips["toy_lsh_hits"]), 1)
        self.assertEqual(clips["toy_clean_kept_count"], 4)

    def test_mixture(self):
        self.assertEqual(np.var([-1, 1, 1, 3]), 2)
        self.assertEqual(np.var([-1, 1, -1, 1]), 1)
        variance = recursive_model_collapse_evolution()["trajectories"]["rho_0.25"]
        self.assertAlmostEqual(variance["sigma_inf_sq"], .25 / (1 - .75*.8415))

    def test_funnel(self):
        stages = emilia_quality_funnel_sim()["stages"]
        self.assertEqual([s['clips'] for s in stages], [4000, 3834, 3702, 2808, 2459, 1909, 1673])
        self.assertEqual([s["stage"] for s in stages[-2:]], ["S5_asr_wer", "S6_dnsmos_snr"])
        sweep = emilia_threshold_sweep((2.5, 3., 3.9, 4.))["rows"]
        for row, count, share, purity in zip(sweep, [1833, 1673, 311, 188],
                                            [39.76, 36.24, 6.95, 4.15], [93.89, 98.57, 100., 100.]):
            self.assertEqual(row["clips"], count)
            self.assertAlmostEqual(row["hour_retention_ratio"] * 100, share, places=2)
            self.assertAlmostEqual(row["final_clean_precision"] * 100, purity, places=2)

    def test_topic_to_figure(self):
        root = Path(__file__).resolve().parents[1]
        for folder in ["chapters", "chapters_en"]:
            text = next((root / folder).glob("23_*.md")).read_text(encoding="utf-8")
            sec_1 = text.split('<a name="sec-23-1"></a>')[1].split('<a name="sec-23-2"></a>')[0]
            sec_2 = text.split('<a name="sec-23-2"></a>')[1].split('<a name="sec-23-3"></a>')[0]
            self.assertIn("fig54_ch11_emilia_data_funnel.png", sec_1)
            self.assertIn("23-3", sec_1)
            self.assertIn("fig55_ch11_multistage_curriculum_mix.png", sec_2)
            self.assertIn("23-7", sec_2)
            ch29 = next((root / folder).glob("29_*.md")).read_text(encoding="utf-8")
            ch30 = next((root / folder).glob("30_*.md")).read_text(encoding="utf-8")
            self.assertIn("fig54_ch11_emilia_data_funnel.png", ch29)
            self.assertIn("fig55_ch11_multistage_curriculum_mix.png", ch30)
