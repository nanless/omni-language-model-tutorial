"""Unit tests for scripts/quant_style.py (Wave A visual & typography contract)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import numpy as np
from PIL import Image

from scripts import quant_style as qs


def _rgba_close(c1: object, c2: object, tol: float = 0.02) -> bool:
    a = mcolors.to_rgba(c1)
    b = mcolors.to_rgba(c2)
    return all(abs(x - y) <= tol for x, y in zip(a, b))


class TestPaletteAndRcParams(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_rc = plt.rcParams.copy()

    def tearDown(self) -> None:
        plt.rcParams.update(self._orig_rc)
        plt.close("all")

    def test_palette_matches_part1_and_part2_contract(self) -> None:
        expected_palette = {
            "blue": "#1F5A92",
            "rust": "#B84A2E",
            "teal": "#237263",
            "ochre": "#B88428",
            "slate": "#4E5968",
            "plum": "#7A4B7B",
        }
        self.assertEqual(qs.PALETTE, expected_palette)
        for const_name in (
            "PAPER_BG",
            "PANEL_BG",
            "GRID_COLOR",
            "SPINE_COLOR",
            "INK_DARK",
            "INK_MUTED",
        ):
            val = getattr(qs, const_name)
            self.assertIsInstance(val, str)
            self.assertTrue(val.startswith("#"))
            # Must parse cleanly as a valid matplotlib color
            mcolors.to_rgba(val)

    def test_configure_quant_rcparams_applies_warm_paper_theme(self) -> None:
        qs.configure_quant_rcparams(base_font_pt=9.8)
        self.assertTrue(plt.rcParams["axes.axisbelow"])
        self.assertEqual(plt.rcParams["figure.facecolor"], qs.PAPER_BG)
        self.assertEqual(plt.rcParams["axes.facecolor"], qs.PANEL_BG)
        self.assertEqual(plt.rcParams["axes.edgecolor"], qs.SPINE_COLOR)
        self.assertEqual(plt.rcParams["grid.color"], qs.GRID_COLOR)
        self.assertGreaterEqual(float(plt.rcParams["font.size"]), 8.0)
        self.assertGreaterEqual(float(plt.rcParams["xtick.labelsize"]), 8.0)
        self.assertGreaterEqual(float(plt.rcParams["ytick.labelsize"]), 8.0)

        with self.assertRaises(ValueError):
            qs.configure_quant_rcparams(base_font_pt=7.0)


class TestFinalizeFigure(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_rc = plt.rcParams.copy()

    def tearDown(self) -> None:
        plt.rcParams.update(self._orig_rc)
        plt.close("all")

    def test_removes_top_right_spines_and_styles_grid_on_standard_and_twinx(self) -> None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
        ax1.plot([0, 1, 2], [1, 3, 2], color=qs.PALETTE["blue"])
        ax2.plot([0, 1, 2], [2, 4, 3], color=qs.PALETTE["teal"])
        ax2_r = ax2.twinx()
        ax2_r.plot([0, 1, 2], [10, 20, 15], color=qs.PALETTE["rust"])

        ret = qs.finalize_figure(fig, min_font_pt=8.0, grid_alpha=0.28)
        self.assertIs(ret, fig)

        # Standard axis: top/right hidden, left/bottom softened to SPINE_COLOR
        self.assertFalse(ax1.spines["top"].get_visible())
        self.assertFalse(ax1.spines["right"].get_visible())
        self.assertTrue(ax1.spines["left"].get_visible())
        self.assertTrue(ax1.spines["bottom"].get_visible())
        self.assertTrue(_rgba_close(ax1.spines["left"].get_edgecolor(), qs.SPINE_COLOR))
        self.assertTrue(_rgba_close(ax1.get_facecolor(), qs.PANEL_BG))
        self.assertTrue(ax1.get_axisbelow())

        # Twinx right axis: top/left/bottom hidden, right visible & softened
        self.assertFalse(ax2_r.spines["top"].get_visible())
        self.assertFalse(ax2_r.spines["left"].get_visible())
        self.assertFalse(ax2_r.spines["bottom"].get_visible())
        self.assertTrue(ax2_r.spines["right"].get_visible())
        self.assertTrue(_rgba_close(ax2_r.spines["right"].get_edgecolor(), qs.SPINE_COLOR))

        # Grid applied on standard axes with alpha=0.28 and warm GRID_COLOR
        fig.canvas.draw()
        y_gridlines = ax1.yaxis.get_gridlines()
        self.assertTrue(any(gl.get_visible() for gl in y_gridlines))
        vis_gl = next(gl for gl in y_gridlines if gl.get_visible())
        self.assertAlmostEqual(float(vis_gl.get_alpha()), 0.28, places=4)
        self.assertTrue(_rgba_close(vis_gl.get_color(), qs.GRID_COLOR))

        # Twinx should NOT have competing gridlines enabled
        self.assertFalse(ax2_r.yaxis._major_tick_kw.get("gridOn", False))

    def test_enforces_min_font_floor_across_all_artist_types(self) -> None:
        plt.rcParams["xtick.labelsize"] = 6.5
        plt.rcParams["ytick.labelsize"] = 6.5
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.plot([0, 1, 2], [0.1, 0.5, 0.9], label="curve")
        ax.set_xlabel("Time (s)", fontsize=6.2)
        ax.set_ylabel("Amplitude", fontsize=6.4)
        ax.set_title("Tiny Title", fontsize=7.0)
        ax.tick_params(axis="x", which="major", labelsize=6.0)
        ax.tick_params(axis="y", which="minor", labelsize="xx-small")
        ax.annotate("peak", xy=(2, 0.9), xytext=(1.2, 0.7), fontsize=6.1)
        ax.text(0.2, 0.8, "note", fontsize=5.8)
        ax.legend(fontsize=6.0, title="Series", title_fontsize=6.3)
        fig.suptitle("Small Suptitle", fontsize=7.2)

        inset = ax.inset_axes([0.55, 0.15, 0.35, 0.30])
        inset.bar([1, 2, 3], [3, 6, 9])
        inset.set_xticks([1, 2, 3])
        inset.set_xticklabels(["1D", "2D", "3D"], fontsize=6.4)
        inset.set_title("Inset", fontsize=6.2)

        qs.finalize_figure(fig, min_font_pt=8.0)
        fig.canvas.draw()

        for txt in fig.findobj(mtext.Text):
            if txt.get_visible() and txt.get_text().strip():
                self.assertGreaterEqual(
                    float(txt.get_fontsize()),
                    8.0 - 1e-6,
                    f"Text {txt.get_text()!r} stayed below 8.0pt: {txt.get_fontsize()}",
                )

    def test_preserves_bar_y_only_grid_and_supports_ndarray_axes_and_special_projections(self) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.0))
        axes[0, 0].bar([0, 1, 2], [2, 5, 3])
        axes[0, 0].grid(axis="y")
        axes[0, 1].imshow(np.arange(9).reshape(3, 3))
        axes[1, 0].plot([0, 1], [0, 1])
        axes[1, 1].plot([0, 1], [1, 0])

        qs.finalize_figure(fig, axes=axes, min_font_pt=8.0, grid_alpha=0.30)

        # Bar chart preserves y-only grid
        self.assertFalse(axes[0, 0].xaxis._major_tick_kw.get("gridOn", False))
        self.assertTrue(axes[0, 0].yaxis._major_tick_kw.get("gridOn", False))

        # Heatmap keeps all 4 frame spines visible (softened to SPINE_COLOR)
        for side in ("top", "right", "left", "bottom"):
            self.assertTrue(axes[0, 1].spines[side].get_visible())
            self.assertTrue(_rgba_close(axes[0, 1].spines[side].get_edgecolor(), qs.SPINE_COLOR))

        # Polar axis handled gracefully without errors
        fig_p = plt.figure(figsize=(4.5, 4.5))
        ax_p = fig_p.add_subplot(1, 1, 1, projection="polar")
        ax_p.plot([0, np.pi / 2, np.pi], [0.2, 0.8, 0.5])
        qs.finalize_figure(fig_p, min_font_pt=8.0)
        fig_p.canvas.draw()

    def test_remove_top_right_spines_false_and_grid_alpha_zero(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        qs.finalize_figure(fig, remove_top_right_spines=False, grid_alpha=0.0)
        self.assertTrue(ax.spines["top"].get_visible())
        self.assertTrue(ax.spines["right"].get_visible())
        self.assertFalse(ax.yaxis._major_tick_kw.get("gridOn", False))

    def test_finalize_preserves_dual_axis_colors_regardless_of_call_order(self) -> None:
        fig, ax_l = plt.subplots()
        ax_r = ax_l.twinx()
        ax_l.plot([0, 1], [1, 2], color=qs.PALETTE["blue"])
        ax_r.plot([0, 1], [10, 20], color=qs.PALETTE["rust"])
        ax_l.set_ylabel("Left")
        ax_r.set_ylabel("Right")

        # Call style_dual_axis BEFORE finalize_figure
        qs.style_dual_axis(ax_l, ax_r, qs.PALETTE["blue"], qs.PALETTE["rust"])
        qs.finalize_figure(fig)

        self.assertTrue(_rgba_close(ax_l.spines["left"].get_edgecolor(), qs.PALETTE["blue"]))
        self.assertTrue(_rgba_close(ax_r.spines["right"].get_edgecolor(), qs.PALETTE["rust"]))


class TestTakeawaySuptitle(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_rc = plt.rcParams.copy()
        qs.configure_quant_rcparams()

    def tearDown(self) -> None:
        plt.rcParams.update(self._orig_rc)
        plt.close("all")

    def test_short_en_and_zh_stay_single_line(self) -> None:
        fig_en, _ = plt.subplots()
        st_en = qs.add_takeaway_suptitle(
            fig_en,
            "Lowering audio frame rate cuts KV cache linearly",
            fontsize=11.5,
            y=0.985,
            max_chars_per_line=58,
        )
        self.assertNotIn("\n", st_en.get_text())
        self.assertAlmostEqual(float(st_en.get_fontsize()), 11.5)
        self.assertIs(fig_en._suptitle, st_en)

        fig_zh, _ = plt.subplots()
        st_zh = qs.add_takeaway_suptitle(
            fig_zh,
            "降帧率与 GQA 联合把长音频显存压低 16 倍",
            max_chars_per_line=58,
        )
        self.assertNotIn("\n", st_zh.get_text())

    def test_long_en_wraps_cleanly_on_word_boundaries(self) -> None:
        fig, _ = plt.subplots()
        headline = (
            "Downsampling speech from 24 kHz raw waveforms to 12.5 Hz streaming "
            "tokens shrinks self-attention compute by more than four orders of magnitude"
        )
        st = qs.add_takeaway_suptitle(fig, headline, max_chars_per_line=58)
        lines = st.get_text().splitlines()
        self.assertGreaterEqual(len(lines), 2)
        for line in lines:
            self.assertLessEqual(len(line), 58)
        # Re-joined words must match original words exactly (zero split words)
        self.assertEqual(" ".join(lines).split(), headline.split())

    def test_long_zh_wraps_cleanly_without_orphan_punctuation(self) -> None:
        fig, _ = plt.subplots()
        zh_long = (
            "全书核心工程矛盾：只有把每秒两万四千个连续声学采样点压缩到十二点五帧流式令牌，"
            "才能让长语音真正放进大语言模型的上下文窗口并满足实时对话延迟预算"
        )
        st = qs.add_takeaway_suptitle(fig, zh_long, max_chars_per_line=58)
        lines = st.get_text().splitlines()
        self.assertGreaterEqual(len(lines), 2)
        for line in lines:
            self.assertFalse(
                line[0] in "，。；：、！？）》」】",
                f"Line started with forbidden closing punctuation: {line!r}",
            )
        self.assertEqual("".join(lines), zh_long)

    def test_mixed_en_zh_preserves_inline_mathtext_spans(self) -> None:
        fig, _ = plt.subplots()
        mixed = (
            "总账单按 $O(K^2)$ 二次方暴涨，导致单分钟均价随轮数 $K$ 线性爬升；"
            "开启前缀缓存且调整基数 $\\theta=10^6$ 可显著抑制成本与遗忘"
        )
        st = qs.add_takeaway_suptitle(fig, mixed, max_chars_per_line=46)
        rendered = st.get_text()
        self.assertIn("$O(K^2)$", rendered)
        self.assertIn("$K$", rendered)
        self.assertIn("$\\theta=10^6$", rendered)
        # Must draw cleanly without mathtext ParseException
        fig.canvas.draw()

        # Regression: line starting and ending with distinct $...$ spans
        fig2, _ = plt.subplots()
        dual_math = "$x$ rises linearly while $O(L^2)$ self-attention explodes quadratically vs $y$"
        st2 = qs.add_takeaway_suptitle(fig2, dual_math, max_chars_per_line=40)
        lines2 = st2.get_text().splitlines()
        self.assertGreaterEqual(len(lines2), 2)
        self.assertIn("$O(L^2)$", st2.get_text())
        fig2.canvas.draw()

    def test_empty_suptitle_raises_value_error(self) -> None:
        fig, _ = plt.subplots()
        with self.assertRaises(ValueError):
            qs.add_takeaway_suptitle(fig, "   ")


class TestBetterCorner(unittest.TestCase):
    def tearDown(self) -> None:
        plt.close("all")

    def test_all_eight_directions_default_labels_and_corners(self) -> None:
        expected_arrows = {
            "up-left": ("↖", "left", "top"),
            "up-right": ("↗", "right", "top"),
            "down-left": ("↙", "left", "bottom"),
            "down-right": ("↘", "right", "bottom"),
            "up": ("↑", "right", "top"),
            "down": ("↓", "right", "bottom"),
            "left": ("←", "left", "top"),
            "right": ("→", "right", "top"),
        }
        for direction, (arrow, ha, va) in expected_arrows.items():
            fig, ax = plt.subplots()
            ax.plot([0, 1], [0, 1])
            badge = qs.add_better_corner(ax, direction)
            self.assertTrue(badge.get_text().startswith(arrow), f"{direction}: {badge.get_text()}")
            self.assertEqual(badge.get_ha(), ha)
            self.assertEqual(badge.get_va(), va)
            self.assertIs(badge.get_transform(), ax.transAxes)
            self.assertGreaterEqual(float(badge.get_fontsize()), 8.0)
            self.assertIsNotNone(badge.get_bbox_patch())
            self.assertTrue(_rgba_close(badge.get_color(), "#1F6F5C"))
            plt.close(fig)

    def test_custom_label_prefix_and_invalid_direction(self) -> None:
        fig, ax = plt.subplots()
        b1 = qs.add_better_corner(ax, "up-left", label="Low bitrate + high PESQ", color=qs.PALETTE["blue"])
        self.assertEqual(b1.get_text(), "↖ Low bitrate + high PESQ")
        self.assertTrue(_rgba_close(b1.get_color(), qs.PALETTE["blue"]))

        b2 = qs.add_better_corner(ax, "up_right", label="↗ Faster & more accurate")
        self.assertEqual(b2.get_text(), "↗ Faster & more accurate")

        with self.assertRaises(ValueError):
            qs.add_better_corner(ax, "diagonal-sideways")


class TestStyleDualAxis(unittest.TestCase):
    def tearDown(self) -> None:
        plt.close("all")

    def test_color_codes_spines_ticks_labels_and_works_both_orders(self) -> None:
        for ylabel_before in (True, False):
            fig, ax_l = plt.subplots()
            ax_r = ax_l.twinx()
            ax_l.plot([0, 1, 2], [1, 2, 3], color=qs.PALETTE["blue"])
            ax_r.plot([0, 1, 2], [50, 80, 70], color=qs.PALETTE["rust"])

            if ylabel_before:
                ax_l.set_ylabel("WER (%)")
                ax_r.set_ylabel("MOS")

            ret_l, ret_r = qs.style_dual_axis(ax_l, ax_r, qs.PALETTE["blue"], qs.PALETTE["rust"])
            self.assertIs(ret_l, ax_l)
            self.assertIs(ret_r, ax_r)

            if not ylabel_before:
                ax_l.set_ylabel("WER (%)")
                ax_r.set_ylabel("MOS")

            fig.canvas.draw()

            # Spines
            self.assertTrue(_rgba_close(ax_l.spines["left"].get_edgecolor(), qs.PALETTE["blue"]))
            self.assertFalse(ax_l.spines["right"].get_visible())
            self.assertFalse(ax_l.spines["top"].get_visible())
            self.assertTrue(_rgba_close(ax_r.spines["right"].get_edgecolor(), qs.PALETTE["rust"]))
            self.assertFalse(ax_r.spines["left"].get_visible())
            self.assertFalse(ax_r.spines["top"].get_visible())
            self.assertFalse(ax_r.spines["bottom"].get_visible())

            # Axis labels
            self.assertTrue(_rgba_close(ax_l.yaxis.label.get_color(), qs.PALETTE["blue"]))
            self.assertTrue(_rgba_close(ax_r.yaxis.label.get_color(), qs.PALETTE["rust"]))

            # Tick labels and tick marks
            vis_l_ticks = [t for t in ax_l.get_yticklabels() if t.get_visible() and t.get_text().strip()]
            vis_r_ticks = [t for t in ax_r.get_yticklabels() if t.get_visible() and t.get_text().strip()]
            self.assertTrue(vis_l_ticks)
            self.assertTrue(vis_r_ticks)
            for t in vis_l_ticks:
                self.assertTrue(_rgba_close(t.get_color(), qs.PALETTE["blue"]))
            for t in vis_r_ticks:
                self.assertTrue(_rgba_close(t.get_color(), qs.PALETTE["rust"]))

            for tk in ax_l.yaxis.get_major_ticks():
                if tk.tick1line.get_visible():
                    self.assertTrue(_rgba_close(tk.tick1line.get_color(), qs.PALETTE["blue"]))
            for tk in ax_r.yaxis.get_major_ticks():
                if tk.tick2line.get_visible():
                    self.assertTrue(_rgba_close(tk.tick2line.get_color(), qs.PALETTE["rust"]))

            plt.close(fig)

    def test_docstring_recommends_stacked_shared_x_subplots(self) -> None:
        doc = (qs.style_dual_axis.__doc__ or "").lower()
        self.assertIn("stacked", doc)
        self.assertIn("shared-x", doc)


class TestSaveFigurePng(unittest.TestCase):
    def tearDown(self) -> None:
        plt.close("all")

    def test_preserves_dpi_and_exact_text_provenance_metadata_via_pillow(self) -> None:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.plot([0, 1, 2], [0, 1, 4], color=qs.PALETTE["blue"])
        qs.add_takeaway_suptitle(fig, "Quadratic growth test figure")
        qs.finalize_figure(fig)

        provenance = {
            "FigureFilename": "fig99_test.png",
            "SourceScript": "scripts/make_quant_part1.py",
            "SourceScriptDigest": "0123456789abcdef",
            "SourceScriptSHA256": "0123456789abcdef" * 4,
            "GeneratorInputs": json.dumps({"scripts/make_quant_part1.py": "a" * 64}, sort_keys=True),
            "NumericalReport": "codes/chapters/ch00/reports/figure99_test.json",
            "NumericalReportDigest": "fedcba9876543210" * 4,
        }

        with tempfile.TemporaryDirectory() as tmpd:
            out = Path(tmpd) / "nested" / "fig99_test.png"
            written = qs.save_figure_png(fig, out, dpi=160, metadata=provenance, tight=True)
            self.assertEqual(written, out)
            self.assertTrue(out.is_file())

            with Image.open(out) as img:
                self.assertEqual(img.format, "PNG")
                # DPI MUST survive Pillow post-processing
                self.assertIn("dpi", img.info)
                dpi_x, dpi_y = img.info["dpi"]
                self.assertAlmostEqual(dpi_x, 160.0, delta=0.1)
                self.assertAlmostEqual(dpi_y, 160.0, delta=0.1)

                # Exact tEXt key set (no stray Matplotlib 'Software' chunk!)
                standard_keys = {"dpi", "gamma", "transparency", "icc_profile", "chromaticity", "aspect", "srgb", "interlace"}
                text_chunks = {k: v for k, v in img.info.items() if k not in standard_keys}
                self.assertEqual(text_chunks, provenance)
                self.assertNotIn("Software", img.info)

    def test_custom_dpi_without_metadata_and_empty_metadata_dict(self) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.plot([0, 1], [0, 1])

        with tempfile.TemporaryDirectory() as tmpd:
            p_nometa = Path(tmpd) / "nometa.png"
            qs.save_figure_png(fig, p_nometa, dpi=220, metadata=None, tight=False)
            with Image.open(p_nometa) as img:
                dpi_x, dpi_y = img.info["dpi"]
                self.assertAlmostEqual(dpi_x, 220.0, delta=0.1)
                self.assertAlmostEqual(dpi_y, 220.0, delta=0.1)

            p_empty = Path(tmpd) / "empty_meta.png"
            qs.save_figure_png(fig, p_empty, dpi=180, metadata={}, tight=True, close=True)
            with Image.open(p_empty) as img:
                dpi_x, dpi_y = img.info["dpi"]
                self.assertAlmostEqual(dpi_x, 180.0, delta=0.1)
                self.assertAlmostEqual(dpi_y, 180.0, delta=0.1)
                self.assertNotIn("Software", img.info)

            # close=True should have removed fig from pyplot manager
            self.assertNotIn(fig.number, plt.get_fignums())

    def test_compatible_with_make_figures_en_monkeypatches(self) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.plot([0, 1], [0, 1])

        calls: list[tuple[str, object]] = []
        orig_savefig = plt.Figure.savefig
        orig_open = Image.open
        orig_pil_save = Image.Image.save

        def hook_savefig(self_fig, fname, *args, **kwargs):
            calls.append(("savefig", kwargs.get("dpi")))
            return orig_savefig(self_fig, fname, *args, **kwargs)

        def hook_open(fp, *args, **kwargs):
            calls.append(("open", Path(fp).name))
            return orig_open(fp, *args, **kwargs)

        def hook_pil_save(self_img, fp, *args, **kwargs):
            if isinstance(fp, (str, Path)):
                calls.append(("pil_save", Path(fp).name, kwargs.get("dpi"), "pnginfo" in kwargs))
            return orig_pil_save(self_img, fp, *args, **kwargs)

        try:
            plt.Figure.savefig = hook_savefig
            Image.open = hook_open
            Image.Image.save = hook_pil_save
            with tempfile.TemporaryDirectory() as tmpd:
                out = Path(tmpd) / "hooked.png"
                qs.save_figure_png(fig, out, dpi=160, metadata={"source_sha256": "b" * 64})
        finally:
            plt.Figure.savefig = orig_savefig
            Image.open = orig_open
            Image.Image.save = orig_pil_save

        self.assertEqual(calls[0], ("savefig", 160))
        self.assertIn(("open", "hooked.png"), calls)
        self.assertEqual(calls[-1], ("pil_save", "hooked.png", (160, 160), True))
        self.assertLess(calls.index(("open", "hooked.png")), len(calls) - 1)

        # Each script must see the same style as when rendered on its own.
        from unittest.mock import patch
        from scripts import make_figures_en as en

        initial = plt.rcParams["axes.linewidth"]
        seen = []

        def simulate_generator(path, run_name):
            seen.append(plt.rcParams["axes.linewidth"])
            plt.rcParams.update({"axes.linewidth": initial + 1.0})

        with patch.object(en.runpy, "run_path", side_effect=simulate_generator):
            self.assertEqual(en.generate_all(["quant.py", "concept.py"]), 0)
        self.assertEqual(seen, [initial, initial])
        self.assertEqual(plt.rcParams["axes.linewidth"], initial)

    def test_opaque_and_transparent_rgba_save_as_compact_rgb_with_dpi_and_text_keys(self) -> None:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.plot([0, 1, 2, 3], [0.2, 0.8, 0.4, 0.9], color=qs.PALETTE["teal"], linewidth=2.4)
        qs.add_takeaway_suptitle(fig, "Compact RGB optimization test")
        qs.finalize_figure(fig)

        provenance = {
            "FigureFilename": "fig98_rgb.png",
            "SourceScript": "scripts/make_quant_part2.py",
            "SourceScriptSHA256": "a" * 64,
        }
        standard_keys = {"dpi", "gamma", "transparency", "icc_profile", "chromaticity", "aspect", "srgb", "interlace"}

        with tempfile.TemporaryDirectory() as tmpd:
            raw_rgba = Path(tmpd) / "raw_rgba.png"
            fig.savefig(raw_rgba, dpi=160, facecolor=qs.PAPER_BG, bbox_inches="tight")
            with Image.open(raw_rgba) as raw_img:
                self.assertEqual(raw_img.mode, "RGBA")

            compact_rgb = Path(tmpd) / "compact_rgb.png"
            qs.save_figure_png(fig, compact_rgb, dpi=160, metadata=provenance, tight=True)
            with Image.open(compact_rgb) as img:
                self.assertEqual(img.mode, "RGB")
                dpi_x, dpi_y = img.info["dpi"]
                self.assertAlmostEqual(dpi_x, 160.0, delta=0.1)
                self.assertAlmostEqual(dpi_y, 160.0, delta=0.1)
                text_chunks = {k: v for k, v in img.info.items() if k not in standard_keys}
                self.assertEqual(text_chunks, provenance)
                self.assertNotIn("Software", img.info)
            self.assertLess(compact_rgb.stat().st_size, raw_rgba.stat().st_size)

            # Semi-transparent facecolor composites cleanly onto PAPER_BG as RGB
            composited_rgb = Path(tmpd) / "composited_rgb.png"
            qs.save_figure_png(fig, composited_rgb, dpi=160, metadata=provenance, facecolor="none", tight=True)
            with Image.open(composited_rgb) as img:
                self.assertEqual(img.mode, "RGB")
                dpi_x, dpi_y = img.info["dpi"]
                self.assertAlmostEqual(dpi_x, 160.0, delta=0.1)
                self.assertAlmostEqual(dpi_y, 160.0, delta=0.1)
                text_chunks = {k: v for k, v in img.info.items() if k not in standard_keys}
                self.assertEqual(text_chunks, provenance)
                # Top-left corner pixel should be composited onto PAPER_BG (#FFFFFF)
                self.assertEqual(img.getpixel((0, 0)), (255, 255, 255))

    def test_auto_palette_quantization_and_continuous_raster_exemptions(self) -> None:
        provenance = {
            "FigureFilename": "fig10_line.png",
            "SourceScript": "scripts/make_quant_part1.py",
            "SourceScriptDigest": "0123456789abcdef",
            "SourceScriptSHA256": "a" * 64,
            "GeneratorInputs": json.dumps({"scripts/make_quant_part1.py": "a" * 64}, sort_keys=True),
            "NumericalReport": "codes/chapters/ch01/reports/figure10_line.json",
            "NumericalReportDigest": "b" * 64,
        }
        standard_keys = {"dpi", "gamma", "transparency", "icc_profile", "chromaticity", "aspect", "srgb", "interlace"}

        with tempfile.TemporaryDirectory() as tmpd:
            # 1. Line/bar/scatter figure with palette_quantize="auto" -> 8-bit "P" (<=256 colors, dither=NONE)
            fig_line, ax_line = plt.subplots(figsize=(6.4, 3.6))
            xs = np.linspace(0.0, 4.0, 50)
            ax_line.plot(xs, np.sin(xs), color=qs.PALETTE["blue"], lw=2.0, label="sin")
            ax_line.scatter(xs[::5], np.cos(xs[::5]), color=qs.PALETTE["rust"], s=24, label="cos")
            ax_line.legend()
            qs.add_takeaway_suptitle(fig_line, "Line and scatter plot quantizes cleanly to 256-color palette")
            qs.finalize_figure(fig_line)
            self.assertFalse(qs.figure_has_continuous_raster(fig_line, "fig10_line.png"))

            p_rgb = Path(tmpd) / "fig10_rgb.png"
            qs.save_figure_png(fig_line, p_rgb, dpi=160, metadata=provenance, palette_quantize=False)
            p_pal = Path(tmpd) / "fig10_line.png"
            qs.save_figure_png(fig_line, p_pal, dpi=160, metadata=provenance, close=True, palette_quantize="auto")

            with Image.open(p_pal) as img:
                self.assertEqual(img.mode, "P")
                dpi_x, dpi_y = img.info["dpi"]
                self.assertAlmostEqual(dpi_x, 160.0, delta=0.1)
                self.assertAlmostEqual(dpi_y, 160.0, delta=0.1)
                text_chunks = {k: v for k, v in img.info.items() if k not in standard_keys}
                self.assertEqual(text_chunks, provenance)
                self.assertNotIn("Software", img.info)
                rgb_arr = np.asarray(img.convert("RGB"))
                # dither=NONE keeps flat corner margin pixels uniform (zero Floyd-Steinberg speckle)
                self.assertEqual(int(np.unique(rgb_arr[:4, :4].reshape(-1, 3), axis=0).shape[0]), 1)
            self.assertLess(p_pal.stat().st_size, p_rgb.stat().st_size)

            # 2. Continuous imshow / pcolormesh figure -> exempted as 24-bit "RGB"
            fig_hm, ax_hm = plt.subplots(figsize=(5.4, 3.6))
            grid = np.outer(np.linspace(0.0, 1.0, 64), np.linspace(0.0, 1.0, 64))
            im = ax_hm.imshow(grid, cmap="magma")
            fig_hm.colorbar(im, ax=ax_hm)
            qs.finalize_figure(fig_hm)
            self.assertTrue(qs.figure_has_continuous_raster(fig_hm, "fig99_heatmap.png"))

            p_hm = Path(tmpd) / "fig99_heatmap.png"
            qs.save_figure_png(fig_hm, p_hm, dpi=160, metadata=provenance, close=True, palette_quantize="auto")
            with Image.open(p_hm) as img_hm:
                self.assertEqual(img_hm.mode, "RGB")

            # 3. Explicit exempted prefixes (fig02/16/32/51/71) stay 24-bit "RGB" even on line plots
            for prefix in ("fig02_", "fig16_", "fig32_", "fig51_", "fig71_"):
                fig_ex, ax_ex = plt.subplots(figsize=(4.2, 2.8))
                ax_ex.plot([0, 1, 2], [0, 1, 0], color=qs.PALETTE["teal"])
                self.assertTrue(qs.figure_has_continuous_raster(fig_ex, f"{prefix}exempt.png"))
                p_ex = Path(tmpd) / f"{prefix}exempt.png"
                qs.save_figure_png(fig_ex, p_ex, dpi=160, close=True, palette_quantize="auto")
                with Image.open(p_ex) as img_ex:
                    self.assertEqual(img_ex.mode, "RGB")

    def test_invalid_metadata_or_dpi_raises(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        with tempfile.TemporaryDirectory() as tmpd:
            out = Path(tmpd) / "bad.png"
            with self.assertRaises(ValueError):
                qs.save_figure_png(fig, out, dpi=0)
            with self.assertRaises(ValueError):
                qs.save_figure_png(fig, out, dpi=160, palette_quantize="bogus")
            with self.assertRaises(TypeError):
                qs.save_figure_png(fig, out, dpi=160, metadata={"bad": 123})  # type: ignore[dict-item]


class TestAuditFigureTypography(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_rc = plt.rcParams.copy()

    def tearDown(self) -> None:
        plt.rcParams.update(self._orig_rc)
        plt.close("all")

    def test_compliant_dual_axis_figure_passes_with_zero_issues(self) -> None:
        qs.configure_quant_rcparams()
        fig, ax_l = plt.subplots(figsize=(7.5, 4.2))
        ax_r = ax_l.twinx()
        ax_l.plot([0, 1, 2], [2.0, 1.2, 0.8], color=qs.PALETTE["blue"], label="WER")
        ax_r.plot([0, 1, 2], [3.5, 4.1, 4.4], color=qs.PALETTE["rust"], label="MOS")
        ax_l.set_xlabel("Steps")
        ax_l.set_ylabel("WER (%)")
        ax_r.set_ylabel("MOS")
        ax_l.set_title("(a) Training trade-off")
        qs.style_dual_axis(ax_l, ax_r, qs.PALETTE["blue"], qs.PALETTE["rust"])
        qs.add_better_corner(ax_l, "up-right", label="Higher MOS / lower WER")
        qs.add_takeaway_suptitle(fig, "Dual-axis figure passes typography and color-matching audit")
        qs.finalize_figure(fig, min_font_pt=8.0)

        issues = qs.audit_figure_typography(fig, min_font_pt=7.8)
        self.assertEqual(issues, [])

    def test_detects_missing_suptitle_small_fonts_and_uncolored_dual_axis(self) -> None:
        fig, ax_l = plt.subplots(figsize=(7.0, 4.0))
        ax_r = ax_l.twinx()
        ax_l.plot([0, 1], [0, 1], color=qs.PALETTE["blue"])
        ax_r.plot([0, 1], [10, 20], color=qs.PALETTE["rust"])
        # Classic Part-1/Part-2 bug: colored ylabels, default black ticks/spines
        ax_l.set_ylabel("Left", color=qs.PALETTE["blue"])
        ax_r.set_ylabel("Right", color=qs.PALETTE["rust"])
        ax_l.text(0.5, 0.5, "micro-note", fontsize=6.2)

        issues = qs.audit_figure_typography(fig, min_font_pt=7.8)
        joined = "\n".join(issues)
        self.assertIn("missing-suptitle", joined)
        self.assertIn("small-font", joined)
        self.assertIn("micro-note", joined)
        self.assertIn("dual-axis", joined)

    def test_detects_small_legend_inset_hidden_suptitle_and_spine_mismatch(self) -> None:
        qs.configure_quant_rcparams()
        fig, ax_l = plt.subplots(figsize=(7.0, 4.0))
        ax_r = ax_l.twinx()
        ax_l.plot([0, 1], [0, 1], color=qs.PALETTE["blue"], label="curve")
        ax_r.plot([0, 1], [10, 20], color=qs.PALETTE["rust"])
        ax_l.set_ylabel("Left")
        ax_r.set_ylabel("Right")
        ax_l.legend(fontsize=6.5, title="TinyLeg", title_fontsize=6.4)
        qs.style_dual_axis(ax_l, ax_r, qs.PALETTE["blue"], qs.PALETTE["rust"])
        # Deliberately break spine color match
        ax_r.spines["right"].set_edgecolor("#000000")
        # Inset with sub-floor tick label
        inset = ax_l.inset_axes([0.55, 0.55, 0.3, 0.3])
        inset.bar([1, 2], [2, 3])
        inset.set_xticks([1, 2])
        inset.set_xticklabels(["A1", "B2"], fontsize=6.2)
        # Hidden suptitle should still trigger missing-suptitle
        st = qs.add_takeaway_suptitle(fig, "Hidden headline")
        st.set_visible(False)

        issues = qs.audit_figure_typography(fig, min_font_pt=7.8)
        joined = "\n".join(issues)
        self.assertIn("missing-suptitle", joined)
        self.assertIn("TinyLeg", joined)
        self.assertIn("A1", joined)
        self.assertIn("right spine color", joined)

    def test_ignores_invisible_small_text_and_does_not_flag_stacked_or_colorbar(self) -> None:
        qs.configure_quant_rcparams()
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6.5, 5.5))
        ax1.plot([0, 1, 2], [1, 2, 3])
        im = ax2.imshow(np.arange(16).reshape(4, 4))
        fig.colorbar(im, ax=ax2)
        hidden = ax1.text(0.5, 2.0, "hidden micro", fontsize=4.0)
        hidden.set_visible(False)
        qs.add_takeaway_suptitle(fig, "Stacked subplots and colorbars are not dual-axis pairs")
        qs.finalize_figure(fig, min_font_pt=8.0)

        issues = qs.audit_figure_typography(fig, min_font_pt=7.8)
        self.assertEqual(issues, [])

    def test_zero_user_warnings_under_strict_warning_mode(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            qs.configure_quant_rcparams()
            fig = plt.figure(figsize=(10.5, 4.2))
            ax_l = fig.add_subplot(1, 2, 1)
            ax_r = ax_l.twinx()
            ax_l.plot([1, 2, 3], [0.2, 0.5, 0.8], color=qs.PALETTE["blue"], label="A")
            ax_r.plot([1, 2, 3], [80, 60, 40], color=qs.PALETTE["rust"], label="B")
            ax_l.set_ylabel("Metric A")
            ax_r.set_ylabel("Metric B")
            ax_l.legend(fontsize=6.5)
            qs.style_dual_axis(ax_l, ax_r, qs.PALETTE["blue"], qs.PALETTE["rust"])
            qs.add_better_corner(ax_l, "up-left", label="Better (upper-left)")

            ax_p = fig.add_subplot(1, 2, 2, projection="polar")
            ax_p.plot([0, np.pi / 2, np.pi], [0.3, 0.9, 0.6], color=qs.PALETTE["teal"])

            qs.add_takeaway_suptitle(
                fig,
                "Strict UserWarning check: zero warnings on twinx, polar, and save_figure_png",
            )
            qs.finalize_figure(fig, min_font_pt=8.0)
            self.assertEqual(qs.audit_figure_typography(fig), [])

            with tempfile.TemporaryDirectory() as tmpd:
                qs.save_figure_png(
                    fig,
                    Path(tmpd) / "strict_test.png",
                    dpi=160,
                    metadata={"source_sha256": "c" * 64, "report_digest": "d" * 64},
                )


if __name__ == "__main__":
    unittest.main()
