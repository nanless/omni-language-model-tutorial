"""Phase 1B regression suite locking figure layout, simulation badges, Avatar Forcing disambiguation, and SVG typography.

Covers the four Phase 1B visual-governance invariants:
1. Cross-platform CJK font discovery (`quant_style.register_system_cjk_fonts` / `resolve_cjk_font`)
   across Linux/macOS/Windows, plus zero errors / zero warnings under
   `audit_figure_layout --strict-font-floor --strict-crowding` whenever the canonical
   authoring font stack (`PingFang SC` + `Helvetica Neue` + condensed print-floor sans) is installed.
2. Explicit panel-level bilingual epistemological badges across all 24 newly badged simulation /
   illustrative quantitative figures (`make_quant_part1.py`: 8; `make_quant_part2.py`: 16), pinning
   exact per-panel badge presence (`True`) vs empirical/closed-form non-simulation (`False`), f-string
   suptitle translation coverage, and zero leaked internal audit jargon.
3. Retention and exact `(label, latency_ms)` AST binding of BOTH homonymous 2026 talking-head papers
   in `fig78(a)` and `fig164(b)` (`Avatar Forcing`, KAIST 2026-01, `500.0 ms` vs `AvatarForcing`,
   ZJU/Kling 2026-03, `514.0 ms`), plus explicit dual naming in `fig136` (`concept_part4.py`).
4. Legible typography across all 6 README hero/duplex SVGs (`<text>` >= 9.6 px, >= 85% at >= 10.0 px,
   `<tspan>` >= 8.4 px, inline `style` + `<style>` CSS font-size audit, zero CJK in `-en.svg`,
   zero U+2225) and concept math formatting (`fig93` `$S \\cup M \\cup E$`).
"""
from __future__ import annotations

import ast
from collections.abc import Collection
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest import mock
from xml.etree import ElementTree as ET

import matplotlib.font_manager as fm

from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts import audit_figure_layout as afl
from scripts import figure_evidence as fe
from scripts import make_figures_en as mfe
from scripts import quant_style as qs

ROOT = Path(__file__).resolve().parents[1]

SPOT_AUDIT_FIGURES = (
    "fig24,fig25,fig33,fig45,fig50,fig61,fig65,fig74,fig78,fig79,fig93,fig132,fig136,fig164"
)
CANONICAL_PRIMARY_CJK_FONT = "PingFang SC"
CANONICAL_PRIMARY_EN_FONT = mfe.ENGLISH_SANS_FONTS[0]  # "Helvetica Neue"
CANONICAL_CONDENSED_PRINT_SANS: tuple[str, ...] = (
    "Arial Narrow",
    "Liberation Sans Narrow",
    "Roboto Condensed",
)


def canonical_spot_audit_font_status(
    installed_faces: Collection[str] | None = None,
    resolved_cjk: str | None = None,
) -> tuple[bool, str]:
    """Check whether the live Matplotlib environment has the canonical authoring font stack.

    The 14-figure live re-render spot audit (`audit_figure_layout.py --lang both
    --fail-on-error --strict-font-floor --strict-crowding`) enforces pixel-level box
    containment, 2px crowding gaps, and zero `matplotlib.font_manager` warnings against
    geometries authored with:
      1. `PingFang SC` as primary Chinese face (`quant_style` & `concept_part1..5`, weight 600),
      2. `Helvetica Neue` as primary English face (`make_figures_en.ENGLISH_SANS_FONTS[0]`),
      3. A condensed print-floor English face (`Arial Narrow` / `Liberation Sans Narrow` /
         `Roboto Condensed`, `quant_style._PRINT_SANS`) used by `apply_print_font_floor(..., english=True)`.

    Headless CI runners (e.g. `ubuntu-latest` with only `DejaVu Sans`, `windows-latest` with
    `Microsoft YaHei`/`Arial`, or `macos-15` VMs without on-demand MobileAsset `PingFang.ttc`
    downloaded) lack one or more of these faces and therefore skip only the font-metric-dependent
    live Matplotlib re-render check with an explicit diagnostic reason, while still running all
    font-discovery, PNG provenance, AST badge, and SVG typography checks.
    """
    if installed_faces is None:
        qs.register_system_cjk_fonts()
        faces = {f.name for f in fm.fontManager.ttflist}
    else:
        faces = set(installed_faces)

    cjk = qs.resolve_cjk_font() if resolved_cjk is None else resolved_cjk
    missing: list[str] = []

    if cjk != CANONICAL_PRIMARY_CJK_FONT or CANONICAL_PRIMARY_CJK_FONT not in faces:
        missing.append(
            f"primary CJK '{CANONICAL_PRIMARY_CJK_FONT}' (resolved '{cjk}')"
        )
    if CANONICAL_PRIMARY_EN_FONT not in faces:
        missing.append(f"primary EN '{CANONICAL_PRIMARY_EN_FONT}'")

    condensed_matches = [name for name in CANONICAL_CONDENSED_PRINT_SANS if name in faces]
    if not condensed_matches:
        missing.append(
            "condensed print-floor EN face ("
            + " / ".join(f"'{n}'" for n in CANONICAL_CONDENSED_PRINT_SANS)
            + ")"
        )
    elif installed_faces is None and (
        not qs._PRINT_SANS or qs._PRINT_SANS[0] not in CANONICAL_CONDENSED_PRINT_SANS
    ):
        active_print = qs._PRINT_SANS[0] if qs._PRINT_SANS else "<none>"
        missing.append(
            f"quant_style._PRINT_SANS[0] active condensed face (got '{active_print}')"
        )

    if missing:
        return False, "missing " + "; ".join(missing)

    return (
        True,
        f"canonical authoring fonts active (CJK='{cjk}', "
        f"EN='{CANONICAL_PRIMARY_EN_FONT}', condensed='{condensed_matches[0]}')",
    )
CJK_FULLWIDTH_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]"
)
AUDIT_JARGON_RE = re.compile(r"\bISS-P\d+-\d+\b")
INLINE_FONT_SIZE_RE = re.compile(r"(?:^|;)\s*font-size\s*:\s*([0-9.]+)\s*(?:px)?\b", re.IGNORECASE)

PART1_SIM_FIGS: tuple[str, ...] = (
    "fig00",
    "fig14",
    "fig15",
    "fig18",
    "fig19",
    "fig28",
    "fig31",
    "fig34",
)
PART2_SIM_FIGS: tuple[str, ...] = (
    "fig45",
    "fig47",
    "fig50",
    "fig72",
    "fig73",
    "fig74",
    "fig76",
    "fig77",
    "fig80",
    "fig84",
    "fig85",
    "fig87",
    "fig160",
    "fig161",
    "fig162",
    "fig163",
)

# Per-panel ground truth: True = simulation / illustrative / synthetic budget panel (MUST carry badge);
# False = empirical benchmark or exact closed-form analytical formula panel (MUST NOT claim simulation).
EXPECTED_PANEL_BADGES: dict[str, dict[str, bool]] = {
    "fig00": {"(a)": False, "(b)": True, "(c)": True},
    "fig14": {"(a)": True, "(b)": True},
    "fig15": {"(a)": True, "(b)": True},
    "fig18": {"(a)": True, "(b)": False},
    "fig19": {"(a)": True, "(b)": True},
    "fig28": {"(a)": True, "(b)": True},
    "fig31": {"(a)": True, "(b)": True},
    "fig34": {"(a)": True, "(b)": True},
    "fig45": {"(a)": True, "(b)": True},
    "fig47": {"(a)": True, "(b)": True},
    "fig50": {"(a)": True, "(b)": True},
    "fig72": {"(a)": True, "(b)": True},
    "fig73": {"(a)": True, "(b)": False},
    "fig74": {"(a)": True, "(b)": True},
    "fig76": {"(a)": True, "(b)": True},
    "fig77": {"(a)": False, "(b)": True},
    "fig80": {"(a)": True, "(b)": True},
    "fig84": {"(a)": True, "(b)": True},
    "fig85": {"(a)": True, "(b)": False},
    "fig87": {"(a)": False, "(b)": True},
    "fig160": {"(a)": True, "(b)": True},
    "fig161": {"(a)": True, "(b)": True},
    "fig162": {"(a)": True, "(b)": True},
    "fig163": {"(a)": False, "(b)": True},
}

ZH_EPISTEMIC_MARKERS: tuple[str, ...] = (
    "仿真",
    "示意",
    "算例",
    "机理模型",
    "典型预算",
    "分段预算设定",
)
EN_EPISTEMIC_MARKERS: tuple[str, ...] = (
    "Sim.",
    "Simulation",
    "Illustrative",
    "Toy",
    "Model",
    "Schematic",
    "Budget",
    "Calc.",
)


def _str_or_pattern_from_ast(node: ast.AST) -> tuple[str, bool, re.Pattern[str] | None]:
    """Return `(string_value, is_literal_constant, fstring_regex)` from a string or f-string AST node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, True, None
    if isinstance(node, ast.JoinedStr):
        lit_parts: list[str] = []
        regex_parts: list[str] = ["^"]
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                lit_parts.append(v.value)
                regex_parts.append(re.escape(v.value))
            else:
                regex_parts.append(r".+?")
        regex_parts.append("$")
        return "".join(lit_parts), False, re.compile("".join(regex_parts), re.DOTALL)
    return "", False, None


def _find_fig_functions(script_rel: str) -> dict[str, ast.FunctionDef]:
    src = (ROOT / script_rel).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=script_rel)
    out: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("make_fig"):
            prefix = node.name[len("make_") :].split("_", 1)[0]
            out[prefix] = node
    return out


def _extract_titles(
    fn: ast.FunctionDef,
) -> list[tuple[str, str, bool, re.Pattern[str] | None]]:
    """Return `[(method_name, title_text, is_literal, fstring_regex)]` for titles."""
    titles: list[tuple[str, str, bool, re.Pattern[str] | None]] = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        func_name = ast.unparse(node.func).rsplit(".", 1)[-1]
        if func_name == "set_title" and node.args:
            txt, is_lit, pat = _str_or_pattern_from_ast(node.args[0])
            if txt:
                titles.append((func_name, txt, is_lit, pat))
        elif func_name == "add_takeaway_suptitle" and len(node.args) >= 2:
            txt, is_lit, pat = _str_or_pattern_from_ast(node.args[1])
            if txt:
                titles.append((func_name, txt, is_lit, pat))
    return titles


def _extract_assigned_list(fn: ast.FunctionDef, var_name: str) -> ast.List:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == var_name:
                    if isinstance(node.value, ast.List):
                        return node.value
    raise AssertionError(f"List assignment {var_name!r} not found in {fn.name}")


class TestPhase1BRegressions(unittest.TestCase):
    def test_cjk_font_discovery_idempotent_across_platforms(self) -> None:
        first = qs.register_system_cjk_fonts()
        count_after_first = len(fm.fontManager.ttflist)
        second = qs.register_system_cjk_fonts()
        count_after_second = len(fm.fontManager.ttflist)

        self.assertEqual(first, second)
        self.assertEqual(count_after_first, count_after_second)
        chosen = qs.resolve_cjk_font()
        self.assertIn(chosen, qs.CJK_FONTS)
        if sys.platform == "darwin" and first:
            self.assertEqual(chosen, "PingFang SC")

    def test_canonical_spot_audit_font_status_matrix(self) -> None:
        ok_mac, msg_mac = canonical_spot_audit_font_status(
            {"PingFang SC", "Helvetica Neue", "Arial Narrow", "DejaVu Sans"},
            "PingFang SC",
        )
        self.assertTrue(ok_mac, msg_mac)
        self.assertIn("PingFang SC", msg_mac)

        ok_ubuntu, msg_ubuntu = canonical_spot_audit_font_status(
            {"DejaVu Sans"},
            "DejaVu Sans",
        )
        self.assertFalse(ok_ubuntu)
        self.assertIn("PingFang SC", msg_ubuntu)
        self.assertIn("Helvetica Neue", msg_ubuntu)
        self.assertIn("Arial Narrow", msg_ubuntu)

        ok_win, msg_win = canonical_spot_audit_font_status(
            {"Microsoft YaHei", "Arial", "DejaVu Sans"},
            "Microsoft YaHei",
        )
        self.assertFalse(ok_win)
        self.assertIn("Microsoft YaHei", msg_win)
        self.assertIn("Helvetica Neue", msg_win)

        ok_macos_ci, msg_macos_ci = canonical_spot_audit_font_status(
            {"Hiragino Sans GB", "Helvetica Neue", "Arial Narrow", "DejaVu Sans"},
            "Hiragino Sans GB",
        )
        self.assertFalse(ok_macos_ci)
        self.assertIn("Hiragino Sans GB", msg_macos_ci)

        ok_no_narrow, msg_no_narrow = canonical_spot_audit_font_status(
            {"PingFang SC", "Helvetica Neue", "Arial", "DejaVu Sans"},
            "PingFang SC",
        )
        self.assertFalse(ok_no_narrow)
        self.assertIn("condensed print-floor EN face", msg_no_narrow)

        with (
            mock.patch(
                f"{__name__}.canonical_spot_audit_font_status",
                return_value=(False, "missing primary CJK 'PingFang SC' (resolved 'DejaVu Sans')"),
            ),
            mock.patch.object(afl, "main") as mock_afl_main,
        ):
            with self.assertRaises(unittest.SkipTest) as skip_ctx:
                self.test_cjk_font_discovery_idempotent_and_spot_layout_zero_defects()
            self.assertIn("canonical authoring fonts", str(skip_ctx.exception))
            self.assertIn("PingFang SC", str(skip_ctx.exception))
            mock_afl_main.assert_not_called()

    def test_cjk_font_discovery_idempotent_and_spot_layout_zero_defects(self) -> None:
        first = qs.register_system_cjk_fonts()
        count_after_first = len(fm.fontManager.ttflist)
        second = qs.register_system_cjk_fonts()
        count_after_second = len(fm.fontManager.ttflist)

        self.assertEqual(first, second)
        self.assertEqual(count_after_first, count_after_second)
        chosen = qs.resolve_cjk_font()
        self.assertIn(chosen, qs.CJK_FONTS)
        if sys.platform == "darwin" and first:
            self.assertEqual(chosen, "PingFang SC")

        is_canonical, reason = canonical_spot_audit_font_status()
        if not is_canonical:
            self.skipTest(
                f"Strict Matplotlib spot-layout audit requires canonical authoring fonts ({reason})"
            )

        rc = afl.main(
            [
                "--lang",
                "both",
                "--fail-on-error",
                "--strict-font-floor",
                "--strict-crowding",
                "--only",
                SPOT_AUDIT_FIGURES,
            ]
        )
        self.assertEqual(rc, 0)

    def test_all_24_simulation_and_illustrative_quant_figures_have_panel_accurate_bilingual_badges(
        self,
    ) -> None:
        translations = strict_json_loads(
            (ROOT / "scripts/figure_en_translations.json").read_bytes()
        )["exact"]

        part1_fns = _find_fig_functions("scripts/make_quant_part1.py")
        part2_fns = _find_fig_functions("scripts/make_quant_part2.py")
        self.assertEqual(len(PART1_SIM_FIGS) + len(PART2_SIM_FIGS), 24)
        self.assertEqual(
            set(EXPECTED_PANEL_BADGES),
            set(PART1_SIM_FIGS) | set(PART2_SIM_FIGS),
        )

        for script_label, fig_ids, fn_map in (
            ("make_quant_part1.py", PART1_SIM_FIGS, part1_fns),
            ("make_quant_part2.py", PART2_SIM_FIGS, part2_fns),
        ):
            for fid in fig_ids:
                with self.subTest(script=script_label, figure=fid):
                    self.assertIn(fid, fn_map, f"Missing generator function for {fid}")
                    fn = fn_map[fid]
                    titles = _extract_titles(fn)
                    self.assertTrue(titles, f"No titles found in {fn.name}")

                    # Zero internal audit IDs baked into any figure string constant
                    for node in ast.walk(fn):
                        if isinstance(node, ast.Constant) and isinstance(node.value, str):
                            self.assertIsNone(
                                AUDIT_JARGON_RE.search(node.value),
                                f"Internal audit ID leaked into {fn.name}: {node.value!r}",
                            )

                    # Verify every literal and f-string title resolves in figure_en_translations.json
                    # (`quant_style.add_takeaway_suptitle` wraps long Chinese suptitles with `\n` before `fig.suptitle`)
                    unwrapped_map = {k.replace("\n", ""): v for k, v in translations.items()}
                    panel_titles: dict[str, tuple[str, str]] = {}
                    for method, zh_t, is_lit, f_pat in titles:
                        if is_lit and CJK_FULLWIDTH_RE.search(zh_t):
                            if method == "set_title":
                                self.assertIn(
                                    zh_t,
                                    translations,
                                    f"Missing EN translation in figure_en_translations.json for {fid}: {zh_t!r}",
                                )
                                en_t = translations[zh_t]
                            else:
                                en_t_opt = translations.get(zh_t) or unwrapped_map.get(
                                    zh_t.replace("\n", "")
                                )
                                self.assertIsNotNone(
                                    en_t_opt,
                                    f"Missing EN suptitle translation in figure_en_translations.json for {fid}: {zh_t!r}",
                                )
                                en_t = str(en_t_opt)
                        elif not is_lit and f_pat is not None and CJK_FULLWIDTH_RE.search(zh_t):
                            matched_vals = [
                                v
                                for k, v in translations.items()
                                if f_pat.match(k) or f_pat.match(k.replace("\n", ""))
                            ]
                            self.assertTrue(
                                matched_vals,
                                f"Missing runtime f-string EN translation key matching {f_pat.pattern!r} in {fid}",
                            )
                            en_t = matched_vals[0]
                        else:
                            continue

                        self.assertIsNone(
                            CJK_FULLWIDTH_RE.search(en_t),
                            f"CJK leaked into EN translation for {fid}: {en_t!r}",
                        )
                        self.assertNotIn("->", en_t)
                        if method == "set_title" and zh_t[:3] in {"(a)", "(b)", "(c)"}:
                            panel_titles[zh_t[:3]] = (zh_t, en_t)

                    expected_panels = EXPECTED_PANEL_BADGES[fid]
                    self.assertEqual(
                        set(panel_titles),
                        set(expected_panels),
                        f"{fid} panel set mismatch: found {sorted(panel_titles)} vs expected {sorted(expected_panels)}",
                    )
                    for panel_tag, should_be_badged in expected_panels.items():
                        zh_p, en_p = panel_titles[panel_tag]
                        has_zh_badge = any(m in zh_p for m in ZH_EPISTEMIC_MARKERS)
                        has_en_badge = any(m.lower() in en_p.lower() for m in EN_EPISTEMIC_MARKERS)
                        if should_be_badged:
                            self.assertTrue(
                                has_zh_badge,
                                f"{fid} {panel_tag} missing ZH simulation/illustrative badge: {zh_p!r}",
                            )
                            self.assertTrue(
                                has_en_badge,
                                f"{fid} {panel_tag} missing EN simulation/illustrative badge: {en_p!r}",
                            )
                        else:
                            self.assertFalse(
                                "仿真" in zh_p or "示意" in zh_p,
                                f"{fid} {panel_tag} empirical/analytical panel mislabeled as simulation: {zh_p!r}",
                            )
                            self.assertFalse(
                                "sim." in en_p.lower()
                                or "simulation" in en_p.lower()
                                or "illustrative" in en_p.lower(),
                                f"{fid} {panel_tag} empirical/analytical EN panel mislabeled: {en_p!r}",
                            )

    def test_fig78_fig164_and_fig136_bind_and_disambiguate_both_avatar_forcing_papers(self) -> None:
        translations = strict_json_loads(
            (ROOT / "scripts/figure_en_translations.json").read_bytes()
        )["exact"]
        part2_fns = _find_fig_functions("scripts/make_quant_part2.py")

        # 1. Exact AST (label -> latency_ms) binding in fig78(a)
        fn78 = part2_fns["fig78"]
        sys_nodes = _extract_assigned_list(fn78, "systems").elts
        lat_nodes = _extract_assigned_list(fn78, "lat_ms").elts
        self.assertEqual(len(sys_nodes), len(lat_nodes))
        fig78_pairs = {
            str(s.value): float(v.value)
            for s, v in zip(sys_nodes, lat_nodes)
            if isinstance(s, ast.Constant)
            and isinstance(s.value, str)
            and isinstance(v, ast.Constant)
            and isinstance(v.value, (int, float))
        }

        # 2. Exact AST (label -> latency_ms) tuple binding in fig164(b)
        fn164 = part2_fns["fig164"]
        par_nodes = _extract_assigned_list(fn164, "paradigms").elts
        fig164_pairs: dict[str, float] = {}
        for elt in par_nodes:
            if isinstance(elt, ast.Tuple) and len(elt.elts) >= 2:
                name_node, lat_node = elt.elts[0], elt.elts[1]
                if (
                    isinstance(name_node, ast.Constant)
                    and isinstance(name_node.value, str)
                    and isinstance(lat_node, ast.Constant)
                    and isinstance(lat_node.value, (int, float))
                ):
                    fig164_pairs[name_node.value] = float(lat_node.value)

        for fid, pair_map in (("fig78", fig78_pairs), ("fig164", fig164_pairs)):
            with self.subTest(figure=fid):
                spaced_items = [(k, v) for k, v in pair_map.items() if "Avatar Forcing" in k]
                unspaced_items = [(k, v) for k, v in pair_map.items() if "AvatarForcing" in k]
                self.assertEqual(len(spaced_items), 1, f"{fid} must have exactly 1 spaced 'Avatar Forcing'")
                self.assertEqual(len(unspaced_items), 1, f"{fid} must have exactly 1 unspaced 'AvatarForcing'")

                kaist_lbl, kaist_ms = spaced_items[0]
                zju_lbl, zju_ms = unspaced_items[0]
                self.assertEqual(kaist_ms, 500.0, f"{fid} KAIST Avatar Forcing must bind to 500.0 ms")
                self.assertEqual(zju_ms, 514.0, f"{fid} ZJU/Kling AvatarForcing must bind to 514.0 ms")
                self.assertIn("KAIST", kaist_lbl)
                self.assertIn("26-01", kaist_lbl)
                self.assertIn("浙大/可灵", zju_lbl)
                self.assertIn("26-03", zju_lbl)

                en_kaist = translations[kaist_lbl]
                self.assertIn("Avatar Forcing", en_kaist)
                self.assertIn("KAIST", en_kaist)
                self.assertIn("26-01", en_kaist)
                self.assertIsNone(CJK_FULLWIDTH_RE.search(en_kaist))

                en_zju = translations[zju_lbl]
                self.assertIn("AvatarForcing", en_zju)
                self.assertIn("ZJU/Kling", en_zju)
                self.assertIn("26-03", en_zju)
                self.assertIsNone(CJK_FULLWIDTH_RE.search(en_zju))

        # 3. Concept diagram fig136 names both Avatar Forcing & AvatarForcing cleanly
        c4_fns = _find_fig_functions("scripts/concept_part4.py")
        fig136_strs = [
            node.value
            for node in ast.walk(c4_fns["fig136"])
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
        dual_zh = [s for s in fig136_strs if "Avatar Forcing" in s and "AvatarForcing" in s]
        self.assertEqual(len(dual_zh), 1, f"fig136 must explicitly distinguish both names, got {fig136_strs}")
        en_136 = translations[dual_zh[0]]
        self.assertIn("Avatar Forcing", en_136)
        self.assertIn("AvatarForcing", en_136)
        self.assertIsNone(CJK_FULLWIDTH_RE.search(en_136))

    def test_readme_svgs_legible_font_floors_and_concept_math_hygiene(self) -> None:
        svg_dir = ROOT / "assets/readme"
        svg_names = (
            "course-cover.svg",
            "course-cover-still.svg",
            "course-cover-en.svg",
            "course-cover-still-en.svg",
            "duplex-compare.svg",
            "duplex-compare-en.svg",
        )

        def _parse_elem_own_font_size(elem: ET.Element) -> float | None:
            style_attr = elem.get("style")
            if style_attr:
                m = INLINE_FONT_SIZE_RE.search(style_attr)
                if m:
                    return float(m.group(1))
            fs = elem.get("font-size")
            if fs is not None:
                return float(fs.replace("px", "").strip())
            return None

        for name in svg_names:
            path = svg_dir / name
            with self.subTest(svg=name):
                raw = path.read_text(encoding="utf-8")
                self.assertNotIn("\u2225", raw)
                if name.endswith("-en.svg"):
                    self.assertIsNone(
                        CJK_FULLWIDTH_RE.search(raw),
                        f"CJK/fullwidth character leaked into {name}",
                    )
                fe.svg_record(path)

                root = ET.fromstring(raw)
                parent_map = {child: parent for parent in root.iter() for child in parent}

                def _effective_font_size(elem: ET.Element) -> float | None:
                    cur: ET.Element | None = elem
                    while cur is not None:
                        own = _parse_elem_own_font_size(cur)
                        if own is not None:
                            return own
                        cur = parent_map.get(cur)
                    return None

                text_sizes: list[float] = []
                tspan_sizes: list[float] = []
                for elem in root.iter():
                    tag = elem.tag.rsplit("}", 1)[-1]
                    if tag == "style":
                        css_text = "".join(elem.itertext())
                        self.assertNotIn(
                            "font-size",
                            css_text.lower(),
                            f"<style> block in {name} must not override font-size via CSS rules",
                        )
                    elif tag == "text" and "".join(elem.itertext()).strip():
                        sz = _effective_font_size(elem)
                        self.assertIsNotNone(sz, f"<text> without font-size in {name}")
                        text_sizes.append(float(sz))
                    elif tag == "tspan":
                        own_ts = _parse_elem_own_font_size(elem)
                        if own_ts is not None:
                            tspan_sizes.append(own_ts)

                self.assertTrue(text_sizes)
                self.assertGreaterEqual(
                    min(text_sizes),
                    9.6,
                    f"{name} contains sub-9.6px <text> element (min={min(text_sizes)}px)",
                )
                ge_10_ratio = sum(1 for s in text_sizes if s >= 10.0) / len(text_sizes)
                self.assertGreaterEqual(
                    ge_10_ratio,
                    0.85,
                    f"{name} has <85% of <text> elements at >=10px ({ge_10_ratio:.1%})",
                )
                for ts in tspan_sizes:
                    self.assertGreaterEqual(ts, 8.4, f"{name} contains sub-8.4px <tspan> ({ts}px)")

        chk = subprocess.run(
            [sys.executable, "scripts/generate_readme_svgs.py", "--check"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(chk.returncode, 0, chk.stderr or chk.stdout)

        # Verify fig93 uses proper LaTeX math `$S \cup M \cup E$` rather than raw Unicode `S∪M∪E`
        c1_fns = _find_fig_functions("scripts/concept_part1.py")
        fig93_strs = [
            node.value
            for node in ast.walk(c1_fns["fig93"])
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
        self.assertFalse(any("S∪M∪E" in s for s in fig93_strs))
        self.assertTrue(any(r"S \cup M \cup E" in s and "$" in s for s in fig93_strs))
        self.assertTrue(any(r"$U_{\mathrm{tool}}$" in s for s in fig93_strs))


if __name__ == "__main__":
    unittest.main()
