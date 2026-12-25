"""Declarative warm-paper SVG layout engine for omni-language-model-tutorial.

Exports the warm-paper theme tokens, self-validating SvgCanvas, text-wrapping
utilities, vector glyph helpers, and six declarative layout builders:
    - PipelineFlow
    - LayerStack
    - TimelineTracks
    - MatrixGrid
    - CompareSplit
    - NodeGraph
"""
from __future__ import annotations

from .layouts import (
    FONT_MONO,
    FONT_SANS,
    FONT_SERIF,
    PALETTE,
    SAFETY_MARGIN,
    SEMANTIC,
    CompareSplit,
    LayerStack,
    MatrixGrid,
    NodeGraph,
    PipelineFlow,
    SvgCanvas,
    TimelineTracks,
    estimate_text_width,
    svg_badge,
    svg_bars,
    svg_grid_cells,
    svg_polyline,
    svg_wave,
    validate_svg_xml,
    wrap_text,
)

__all__ = [
    "FONT_MONO",
    "FONT_SANS",
    "FONT_SERIF",
    "PALETTE",
    "SAFETY_MARGIN",
    "SEMANTIC",
    "SvgCanvas",
    "PipelineFlow",
    "LayerStack",
    "TimelineTracks",
    "MatrixGrid",
    "CompareSplit",
    "NodeGraph",
    "estimate_text_width",
    "wrap_text",
    "validate_svg_xml",
    "svg_polyline",
    "svg_wave",
    "svg_bars",
    "svg_grid_cells",
    "svg_badge",
]
