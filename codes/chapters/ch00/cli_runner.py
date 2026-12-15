"""Zero-external-dependency CLI runner shared by all 23 zero-GPU chapter suites.

Provides a unified, beginner-friendly command-line interface across every chapter
and appendix experiment runner (`ch00`..`ch19`, `appendix_a`..`appendix_c`)
using only the Python standard library.

Standard CLI flags supported by every chapter using this module:
    --list                   Display an aligned table of exercises (no execution).
    --exercise E03-04        Run specific exercise(s); repeatable or comma-separated,
                             case-insensitive, with friendly suggestions on typos.
    --tier 1|2|3|4           Filter by difficulty tier (repeatable/comma-separated).
    --trace                  Show beginner-friendly step-by-step intermediate trace.
    --json                   Emit deterministic machine-readable JSON (NumPy-safe).
    --lang zh|en             Select Chinese (default) or English output.
    --quiet                  Suppress all stdout and return the results dict cleanly.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, fields, is_dataclass
import difflib
from enum import Enum
import inspect
import io
import json
import math
from pathlib import Path, PurePath
import sys
from typing import Any, Literal, TextIO
import unicodedata

__all__ = [
    "EPISTEMIC_LABELS",
    "TIER_LABELS",
    "ChapterCLI",
    "ExerciseJSONEncoder",
    "ExerciseSpec",
    "format_trace_step",
    "run_chapter_cli",
    "to_jsonable",
]

EpistemicKind = Literal["exact", "mechanistic_toy", "stylized_model"]
LangCode = Literal["zh", "en"]

# Tier number -> (ZH short badge, EN short badge, ZH full name, EN full name)
TIER_LABELS: dict[int, dict[str, str]] = {
    1: {
        "badge_zh": "[T1 热身]",
        "badge_en": "[T1 Warmup]",
        "name_zh": "热身直觉",
        "name_en": "Warmup",
    },
    2: {
        "badge_zh": "[T2 推导]",
        "badge_en": "[T2 Derivation]",
        "name_zh": "手算推导",
        "name_en": "Hand Derivation",
    },
    3: {
        "badge_zh": "[T3 实验]",
        "badge_en": "[T3 Code Lab]",
        "name_zh": "代码实验",
        "name_en": "Code Lab",
    },
    4: {
        "badge_zh": "[T4 系统]",
        "badge_en": "[T4 System]",
        "name_zh": "系统设计",
        "name_en": "System Design",
    },
}

# Epistemic category -> bilingual display labels
EPISTEMIC_LABELS: dict[str, dict[str, str]] = {
    "exact": {
        "badge_zh": "[精确算法]",
        "badge_en": "[Exact Algorithm]",
        "name_zh": "精确算法",
        "name_en": "Exact Algorithm",
    },
    "mechanistic_toy": {
        "badge_zh": "[机理仿真]",
        "badge_en": "[Mechanistic Toy]",
        "name_zh": "机理仿真",
        "name_en": "Mechanistic Toy",
    },
    "stylized_model": {
        "badge_zh": "[现象学模型]",
        "badge_en": "[Stylized Model]",
        "name_zh": "现象学模型",
        "name_en": "Stylized Model",
    },
}

_VALID_TIERS: tuple[int, ...] = (1, 2, 3, 4)
_VALID_EPISTEMICS: tuple[str, ...] = ("exact", "mechanistic_toy", "stylized_model")
_VALID_LANGS: tuple[str, ...] = ("zh", "en")


# ---------------------------------------------------------------------------
# Duck-typed NumPy & JSON serialization helpers (strictly stdlib-only)
# ---------------------------------------------------------------------------

def _is_numpy_like(obj: Any) -> bool:
    """Detect NumPy scalars and ndarrays by duck-typing without importing numpy."""
    if isinstance(obj, type):
        return False
    shape = getattr(obj, "shape", None)
    return (
        isinstance(shape, tuple)
        and hasattr(obj, "dtype")
        and callable(getattr(obj, "tolist", None))
    )


def _is_numpy_scalar(obj: Any) -> bool:
    """Return True for 0-D NumPy scalars or 0-D ndarrays."""
    return _is_numpy_like(obj) and obj.shape == () and callable(getattr(obj, "item", None))


def _is_numpy_array(obj: Any) -> bool:
    """Return True for N-D (ndim >= 1) array-like objects such as numpy.ndarray."""
    return _is_numpy_like(obj) and len(obj.shape) > 0


def _coerce_json_key(key: Any) -> str | int | float | bool | None:
    """Convert mapping keys (including NumPy scalar keys) into JSON-valid keys."""
    if _is_numpy_scalar(key):
        key = key.item()
    if isinstance(key, Enum):
        key = key.value
    if isinstance(key, (str, int, float, bool)) or key is None:
        return key
    return str(key)


def to_jsonable(obj: Any, *, _path: str = "$") -> Any:
    """Recursively convert arbitrary exercise results into deterministic JSON-native values.

    Handles Python builtins, NumPy scalars/ndarrays (via duck-typing), dataclasses,
    ``pathlib.Path``, ``complex``, ``Enum``, and ``set``/``frozenset`` cleanly.
    """
    if obj is None:
        return None
    if _is_numpy_scalar(obj):
        return to_jsonable(obj.item(), _path=_path)
    if _is_numpy_array(obj):
        return to_jsonable(obj.tolist(), _path=_path)
    if isinstance(obj, Enum):
        return to_jsonable(obj.value, _path=_path)
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite JSON number at {_path}")
    if isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, complex):
        return to_jsonable({"real": obj.real, "imag": obj.imag}, _path=_path)
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name), _path=f"{_path}.{f.name}") for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {_coerce_json_key(k): to_jsonable(v, _path=f"{_path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v, _path=f"{_path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, (set, frozenset)):
        ordered = sorted(obj, key=lambda item: (type(item).__name__, str(item)))
        return [to_jsonable(v, _path=f"{_path}[{i}]") for i, v in enumerate(ordered)]
    if isinstance(obj, (bytes, bytearray)):
        return list(obj)
    return obj


class ExerciseJSONEncoder(json.JSONEncoder):
    """Deterministic stdlib-only JSON encoder supporting NumPy types and dataclasses."""

    def default(self, obj: Any) -> Any:
        if _is_numpy_scalar(obj):
            val = obj.item()
            if isinstance(val, complex):
                return {"real": float(val.real), "imag": float(val.imag)}
            return val
        if _is_numpy_array(obj):
            return obj.tolist()
        if isinstance(obj, complex):
            return {"real": float(obj.real), "imag": float(obj.imag)}
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, PurePath):
            return obj.as_posix()
        if is_dataclass(obj) and not isinstance(obj, type):
            return {f.name: getattr(obj, f.name) for f in fields(obj)}
        if isinstance(obj, (set, frozenset)):
            return sorted(obj, key=lambda item: (type(item).__name__, str(item)))
        if isinstance(obj, (bytes, bytearray)):
            return list(obj)
        return super().default(obj)


# ---------------------------------------------------------------------------
# Display & beginner-friendly formatting helpers
# ---------------------------------------------------------------------------

def _display_width(text: str) -> int:
    """Compute monospace terminal column width, counting East Asian Wide chars as 2."""
    width = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _pad_display(text: str, target_width: int) -> str:
    """Right-pad *text* with ASCII spaces to reach *target_width* terminal columns."""
    pad = max(0, target_width - _display_width(text))
    return text + (" " * pad)


def _format_float(val: float) -> str:
    """Format a float cleanly for beginners without noisy trailing zeros."""
    if math.isnan(val):
        return "nan"
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    if val == 0.0:
        return "0.0"
    abs_val = abs(val)
    if abs_val < 1e-4 or abs_val >= 1e7:
        return f"{val:.4e}"
    text = f"{val:.6f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    return text


def _format_scalar(val: Any) -> str:
    """Format a scalar value concisely."""
    if _is_numpy_scalar(val):
        val = val.item()
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return _format_float(val)
    if isinstance(val, complex):
        sign = "+" if val.imag >= 0 else "-"
        return f"({_format_float(val.real)}{sign}{_format_float(abs(val.imag))}j)"
    if isinstance(val, PurePath):
        return val.as_posix()
    if isinstance(val, Enum):
        return _format_scalar(val.value)
    return str(val)


def _format_array_value(arr: Any) -> str:
    """Summarize an N-D array concisely (full list if small, stats + preview if large)."""
    size = int(getattr(arr, "size", 0))
    dtype_str = str(getattr(arr, "dtype", ""))
    if size == 0:
        return "[]"
    if size <= 8:
        return _format_value(arr.tolist())

    ravel = getattr(arr, "ravel", None)
    head_items = ravel()[:4].tolist() if callable(ravel) else arr.tolist()[:4]
    head_str = "[" + ", ".join(_format_scalar(x) for x in head_items) + ", ...]"

    parts = [f"size={size}"]
    if dtype_str:
        parts.append(f"dtype={dtype_str}")

    if dtype_str == "bool":
        try:
            n_true = int(arr.sum())
            parts.append(f"true={n_true}/{size}")
        except Exception:
            pass
    elif not any(isinstance(x, (complex, str, bytes)) for x in head_items):
        try:
            parts.append(f"min={_format_scalar(arr.min())}")
            parts.append(f"max={_format_scalar(arr.max())}")
            parts.append(f"mean={_format_scalar(arr.mean())}")
        except Exception:
            pass

    parts.append(f"head={head_str}")
    return f"array[{', '.join(parts)}]"


def _format_value(val: Any, *, max_seq_items: int = 8) -> str:
    """Format any exercise result value in a readable, bounded single-line form."""
    if _is_numpy_scalar(val):
        return _format_scalar(val.item())
    if _is_numpy_array(val):
        return _format_array_value(val)
    if val is None:
        return "None"
    if isinstance(val, (bool, int, float, complex, PurePath, Enum)):
        return _format_scalar(val)
    if isinstance(val, str):
        return val
    if is_dataclass(val) and not isinstance(val, type):
        items = ", ".join(f"{f.name}={_format_value(getattr(val, f.name))}" for f in fields(val))
        return f"{type(val).__name__}({items})"
    if isinstance(val, Mapping):
        entries = [f"{k}={_format_value(v)}" for k, v in val.items()]
        if len(entries) <= 6:
            return "{" + ", ".join(entries) + "}"
        return "{" + ", ".join(entries[:6]) + f", ... ({len(entries)} keys)}}"
    if isinstance(val, (list, tuple)):
        open_b, close_b = ("[", "]") if isinstance(val, list) else ("(", ")")
        if len(val) <= max_seq_items:
            return open_b + ", ".join(_format_value(x) for x in val) + close_b
        preview = ", ".join(_format_value(x) for x in val[:4])
        return f"{open_b}{preview}, ... (len={len(val)}){close_b}"
    if isinstance(val, (set, frozenset)):
        ordered = sorted(val, key=lambda item: (type(item).__name__, str(item)))
        return _format_value(ordered, max_seq_items=max_seq_items)
    return str(val)


def format_trace_step(
    step_no: int,
    label: str,
    value: Any,
    *,
    shape: tuple[int, ...] | None = None,
    unit: str = "",
) -> str:
    """Format a single beginner-friendly step line for ``--trace`` logging.

    Parameters
    ----------
    step_no:
        1-based (or 0-based) step number displayed as ``[Step 01]``.
    label:
        Human-readable description of the intermediate quantity.
    value:
        Intermediate scalar, array, list, mapping, or text note.
    shape:
        Optional tensor/array shape tuple. When omitted and *value* is an N-D
        NumPy array, the shape is detected automatically.
    unit:
        Optional physical or information unit (e.g. ``"dB"``, ``"ms"``, ``"Hz"``).
    """
    resolved_shape = shape
    if resolved_shape is None and _is_numpy_array(value):
        resolved_shape = tuple(int(dim) for dim in value.shape)

    step_tag = f"[Step {step_no:02d}]" if step_no >= 0 else f"[Step {step_no}]"
    shape_part = ""
    if resolved_shape is not None:
        shape_tuple = tuple(int(dim) for dim in resolved_shape)
        shape_part = f" (shape={shape_tuple})"
    val_str = _format_value(value)
    unit_part = f" {unit.strip()}" if unit and unit.strip() else ""
    return f"  {step_tag} {label}{shape_part}: {val_str}{unit_part}"


def _result_to_items(result: Any) -> list[tuple[str, Any]] | None:
    """Extract ordered (key, value) pairs from a mapping or dataclass result."""
    if isinstance(result, Mapping):
        return [(str(k), v) for k, v in result.items()]
    if is_dataclass(result) and not isinstance(result, type):
        return [(f.name, getattr(result, f.name)) for f in fields(result)]
    return None


def _synthesize_trace_lines(result: Any) -> list[str]:
    """Generate step-by-step trace lines when an exercise does not emit custom trace logs."""
    items = _result_to_items(result)
    if items is None:
        return [format_trace_step(1, "result", result)]
    if not items:
        return [format_trace_step(1, "result", "{}")]
    lines: list[str] = []
    for idx, (key, val) in enumerate(items, start=1):
        inferred_shape: tuple[int, ...] | None = None
        if _is_numpy_array(val):
            inferred_shape = tuple(int(d) for d in val.shape)
        elif isinstance(val, list) and val and all(isinstance(row, list) for row in val):
            row_lens = {len(row) for row in val}
            if len(row_lens) == 1:
                inferred_shape = (len(val), next(iter(row_lens)))
        lines.append(format_trace_step(idx, key, val, shape=inferred_shape))
    return lines


def _format_default_summary(result: Any) -> list[str]:
    """Pretty-print a result dict, dataclass, or value as clean aligned lines."""
    items = _result_to_items(result)
    if items is None:
        return [f"  {_format_value(result)}"]
    if not items:
        return ["  (empty)"]

    max_key_w = max(_display_width(k) for k, _ in items)
    lines: list[str] = []
    for key, val in items:
        padded_key = _pad_display(key, max_key_w)
        if isinstance(val, Mapping) and len(val) > 4:
            lines.append(f"  {padded_key} :")
            sub_items = [(str(sk), sv) for sk, sv in val.items()]
            sub_w = max(_display_width(sk) for sk, _ in sub_items)
            for sk, sv in sub_items:
                lines.append(f"    {_pad_display(sk, sub_w)} : {_format_value(sv)}")
        else:
            lines.append(f"  {padded_key} : {_format_value(val)}")
    return lines


def _render_custom_summary(
    formatter: Callable[[Any], str] | str,
    result: Any,
) -> list[str]:
    """Render an ExerciseSpec's optional summary_zh / summary_en formatter."""
    if callable(formatter):
        text = str(formatter(result)).rstrip()
        if not text:
            return _format_default_summary(result)
        return [f"  {line}" if line else "" for line in text.splitlines()]

    # String summary: support format templates (e.g. "SQNR={sqnr_8bit_db} dB") or
    # plain explanatory notes shown right above the default metric table.
    note = formatter.strip()
    items = _result_to_items(result)
    if "{" in note and items is not None:
        mapping = dict(items)
        try:
            rendered = note.format_map(mapping)
            return [f"  {line}" if line else "" for line in rendered.splitlines()]
        except (KeyError, ValueError, IndexError):
            pass

    lines = [f"  {line}" if line else "" for line in note.splitlines()] if note else []
    lines.extend(_format_default_summary(result))
    return lines


# ---------------------------------------------------------------------------
# Exercise specification & CLI runner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExerciseSpec:
    """Declarative specification for one deterministic zero-GPU chapter exercise.

    Attributes
    ----------
    id:
        Canonical exercise identifier, e.g. ``"E03-04"`` or ``"21.1"``.
    tier:
        Pedagogical difficulty tier:
        ``1`` = Warmup, ``2`` = Hand Derivation, ``3`` = Code Lab, ``4`` = System Design.
    title_zh:
        Concise Chinese title.
    title_en:
        Concise English title.
    equations:
        Tuple of textbook equation references, e.g. ``("Eq. 3-7", "Eq. 3-8")``.
    epistemic:
        Epistemic boundary classification:
        ``"exact"``, ``"mechanistic_toy"``, or ``"stylized_model"``.
    fn:
        Zero-arg callable or callable accepting ``trace: bool = False`` (and
        optionally ``lang: str = "zh"``), returning a dict or dataclass of results.
    summary_zh:
        Optional Chinese summary formatter callable ``(result) -> str`` or string note.
    summary_en:
        Optional English summary formatter callable ``(result) -> str`` or string note.
    section:
        Optional textbook section reference, e.g. ``"§3.2"``.
    kernel:
        Optional core module path, e.g. ``"ch03/core/vq_rvq_fsq.py"``.
    try_it_zh:
        Optional Chinese "try tweaking a parameter" prompt shown in cards.
    try_it_en:
        Optional English "try tweaking a parameter" prompt shown in cards.
    """

    id: str
    tier: int
    title_zh: str
    title_en: str
    equations: tuple[str, ...]
    epistemic: EpistemicKind
    fn: Callable[..., Any]
    summary_zh: Callable[[Any], str] | str | None = None
    summary_en: Callable[[Any], str] | str | None = None
    section: str = ""
    kernel: str = ""
    try_it_zh: str = ""
    try_it_en: str = ""
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("ExerciseSpec.id must be a non-empty string")
        object.__setattr__(self, "id", self.id.strip())

        if isinstance(self.tier, bool) or not isinstance(self.tier, int) or self.tier not in TIER_LABELS:
            raise ValueError(
                f"ExerciseSpec.tier for {self.id!r} must be one of {_VALID_TIERS}, got {self.tier!r}"
            )

        if self.epistemic not in EPISTEMIC_LABELS:
            raise ValueError(
                f"ExerciseSpec.epistemic for {self.id!r} must be one of {_VALID_EPISTEMICS}, "
                f"got {self.epistemic!r}"
            )

        if not callable(self.fn):
            raise TypeError(f"ExerciseSpec.fn for {self.id!r} must be callable")

        if isinstance(self.equations, str):
            eq_clean = self.equations.strip()
            object.__setattr__(self, "equations", (eq_clean,) if eq_clean else ())
        elif isinstance(self.equations, Iterable):
            normalized = tuple(str(eq).strip() for eq in self.equations if str(eq).strip())
            object.__setattr__(self, "equations", normalized)
        else:
            raise TypeError(f"ExerciseSpec.equations for {self.id!r} must be an iterable of strings")

        for field_name in ("summary_zh", "summary_en"):
            val = getattr(self, field_name)
            if val is not None and not isinstance(val, str) and not callable(val):
                raise TypeError(
                    f"ExerciseSpec.{field_name} for {self.id!r} must be None, str, or callable"
                )

    @property
    def textbook_ids(self) -> tuple[str, ...]:
        """Resolve the book's exercise namespace without stealing a CLI alias."""
        if self.id in {"E09-09", "E09-10", "E09-11", "E09-12"}:
            return ()  # Additional lab-only exercises
        if self.id.startswith("E21-"):
            # Appendix B has four paired cards and four single-case cards.
            groups = ((1, 2), (3, 4), (5, 6), (7, 8), (9,), (10,), (11,), (12,))
            for number, cases in enumerate(groups, 1):
                if self.id == f"E21-{number:02d}":
                    return tuple(f"E21-{case:02d}" for case in cases)
        if self.id.startswith("22."):
            return tuple(alias for alias in self.aliases if alias.startswith("E22-"))
        return (self.id,)

    def title(self, lang: str = "zh") -> str:
        """Return localized exercise title, falling back cleanly if one side is empty."""
        if lang == "en":
            return self.title_en or self.title_zh
        return self.title_zh or self.title_en

    def tier_badge(self, lang: str = "zh") -> str:
        """Return localized difficulty tier badge."""
        key = "badge_en" if lang == "en" else "badge_zh"
        return TIER_LABELS[self.tier][key]

    def epistemic_badge(self, lang: str = "zh") -> str:
        """Return localized epistemic classification badge."""
        key = "badge_en" if lang == "en" else "badge_zh"
        return EPISTEMIC_LABELS[self.epistemic][key]

    def equations_text(self, empty: str = "-") -> str:
        """Join equation references for display."""
        return ", ".join(self.equations) if self.equations else empty

    def summary_formatter(self, lang: str = "zh") -> Callable[[Any], str] | str | None:
        """Select localized summary formatter, falling back to the alternate language."""
        if lang == "en":
            return self.summary_en if self.summary_en is not None else self.summary_zh
        return self.summary_zh if self.summary_zh is not None else self.summary_en

    def try_it(self, lang: str = "zh") -> str:
        """Return localized beginner experimentation prompt if configured."""
        if lang == "en":
            return self.try_it_en or self.try_it_zh
        return self.try_it_zh or self.try_it_en


class _StreamArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass honoring dynamic or injected stdout/stderr streams."""

    def __init__(
        self,
        *args: Any,
        out_stream: TextIO | None = None,
        err_stream: TextIO | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._out_stream = out_stream
        self._err_stream = err_stream

    def _print_message(self, message: str, file: TextIO | None = None) -> None:
        if not message:
            return
        if file is sys.stdout or file is None:
            target = self._out_stream if self._out_stream is not None else sys.stdout
        elif file is sys.stderr:
            target = self._err_stream if self._err_stream is not None else sys.stderr
        else:
            target = file
        target.write(message)


def _invoke_exercise_fn(
    fn: Callable[..., Any],
    *,
    trace: bool,
    lang: str,
) -> tuple[Any, list[str]]:
    """Invoke *fn*, passing ``trace``/``lang`` only when accepted, capturing stdout."""
    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None

    if sig is not None:
        params = sig.parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        trace_param = params.get("trace")
        if (
            trace_param is not None
            and trace_param.kind is not inspect.Parameter.POSITIONAL_ONLY
        ) or has_var_kw:
            kwargs["trace"] = trace
        lang_param = params.get("lang")
        if lang_param is not None and lang_param.kind is not inspect.Parameter.POSITIONAL_ONLY:
            kwargs["lang"] = lang

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(**kwargs)
    captured = buf.getvalue().splitlines()
    return result, captured


class ChapterCLI:
    """Unified, reusable CLI runner for a single chapter's exercise suite."""

    def __init__(
        self,
        chapter_id: str,
        title_zh: str,
        title_en: str,
        specs: Sequence[ExerciseSpec],
        *,
        stream: TextIO | None = None,
        err_stream: TextIO | None = None,
    ) -> None:
        if not isinstance(chapter_id, str) or not chapter_id.strip():
            raise ValueError("chapter_id must be a non-empty string")
        self.chapter_id = chapter_id.strip()
        self.title_zh = title_zh
        self.title_en = title_en
        self._stream = stream
        self._err_stream = err_stream

        seen_lower: dict[str, str] = {}
        ordered_specs: list[ExerciseSpec] = []
        spec_map: dict[str, ExerciseSpec] = {}
        lookup_lower: dict[str, ExerciseSpec] = {}

        for spec in specs:
            if not isinstance(spec, ExerciseSpec):
                raise TypeError(f"Expected ExerciseSpec instance, got {type(spec).__name__}")
            key_lower = spec.id.lower()
            if key_lower in seen_lower:
                raise ValueError(
                    f"Duplicate exercise ID (case-insensitive): {spec.id!r} conflicts with {seen_lower[key_lower]!r}"
                )
            seen_lower[key_lower] = spec.id
            ordered_specs.append(spec)
            spec_map[spec.id] = spec
            lookup_lower[key_lower] = spec
            for alias in spec.aliases:
                al_clean = str(alias).strip()
                if not al_clean:
                    continue
                al_lower = al_clean.lower()
                if al_lower in seen_lower:
                    raise ValueError(f"Duplicate exercise alias {al_clean!r} conflicts with {seen_lower[al_lower]!r}")
                seen_lower[al_lower] = spec.id
                lookup_lower[al_lower] = spec

        self.specs: tuple[ExerciseSpec, ...] = tuple(ordered_specs)
        self.spec_map: dict[str, ExerciseSpec] = spec_map
        self._lookup_lower: dict[str, ExerciseSpec] = lookup_lower

    def _out(self) -> TextIO:
        return self._stream if self._stream is not None else sys.stdout

    def _err(self) -> TextIO:
        return self._err_stream if self._err_stream is not None else sys.stderr

    def chapter_title(self, lang: str = "zh") -> str:
        """Return localized chapter title."""
        if lang == "en":
            return self.title_en or self.title_zh
        return self.title_zh or self.title_en

    def build_parser(self) -> argparse.ArgumentParser:
        """Construct the standardized argparse CLI parser for this chapter."""
        parser = _StreamArgumentParser(
            prog=f"{self.chapter_id}",
            description=f"{self.title_zh} / {self.title_en}",
            out_stream=self._stream,
            err_stream=self._err_stream,
        )
        parser.add_argument(
            "--list",
            action="store_true",
            help="List exercises with Tier, Epistemic badge, equations, and title without executing.",
        )
        parser.add_argument(
            "-e",
            "--exercise",
            action="append",
            metavar="ID[,ID...]",
            help="Run specific exercise ID(s); repeatable or comma-separated, case-insensitive.",
        )
        parser.add_argument(
            "--tier",
            action="append",
            metavar="1|2|3|4",
            help="Filter by difficulty tier (1=Warmup, 2=Derivation, 3=Code Lab, 4=System); repeatable or comma-separated.",
        )
        parser.add_argument(
            "--trace",
            action="store_true",
            help="Enable beginner-friendly step-by-step intermediate trace output.",
        )
        parser.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            help="Print deterministic machine-readable JSON output.",
        )
        parser.add_argument(
            "--lang",
            choices=_VALID_LANGS,
            default="zh",
            help="Output language: zh (default) or en.",
        )
        parser.add_argument(
            "-q",
            "--quiet",
            action="store_true",
            help="Suppress all stdout output and return the results dictionary cleanly.",
        )
        return parser

    def _parse_tier_tokens(
        self,
        raw_tiers: Sequence[str] | None,
        parser: argparse.ArgumentParser,
        lang: str,
    ) -> set[int] | None:
        if not raw_tiers:
            return None
        tiers: set[int] = set()
        for entry in raw_tiers:
            parts = [tok.strip() for tok in entry.split(",")]
            if not any(parts):
                msg = (
                    "无效的 --tier 参数：不能为空。有效值为 1, 2, 3, 4。"
                    if lang == "zh"
                    else "Invalid --tier value: empty string. Valid tiers: 1, 2, 3, 4."
                )
                parser.error(msg)
            for tok in parts:
                if not tok:
                    continue
                try:
                    t_val = int(tok)
                except ValueError:
                    t_val = -1
                if t_val not in TIER_LABELS:
                    msg = (
                        f"无效的 --tier 值 {tok!r}。有效难度分级为：1（热身）、2（手算推导）、3（代码实验）、4（系统设计）。"
                        if lang == "zh"
                        else f"Invalid --tier value {tok!r}. Valid tiers: 1 (Warmup), 2 (Hand Derivation), 3 (Code Lab), 4 (System Design)."
                    )
                    parser.error(msg)
                tiers.add(t_val)
        return tiers

    def _resolve_selected_specs(
        self,
        raw_exercises: Sequence[str] | None,
        tier_filter: set[int] | None,
        parser: argparse.ArgumentParser,
        lang: str,
    ) -> list[ExerciseSpec]:
        if raw_exercises:
            requested_tokens: list[str] = []
            for entry in raw_exercises:
                parts = [tok.strip() for tok in entry.split(",")]
                non_empty = [p for p in parts if p]
                if not non_empty:
                    valid_ids = ", ".join(s.id for s in self.specs)
                    msg = (
                        f"无效的 --exercise 参数（不能为空）。本章有效练习 ID：{valid_ids}"
                        if lang == "zh"
                        else f"Invalid --exercise argument (empty). Valid IDs for {self.chapter_id}: {valid_ids}"
                    )
                    parser.error(msg)
                requested_tokens.extend(non_empty)

            selected: list[ExerciseSpec] = []
            seen_ids: set[str] = set()
            unknown: list[str] = []
            for tok in requested_tokens:
                spec = self._lookup_lower.get(tok.lower())
                if spec is None:
                    unknown.append(tok)
                elif spec.id not in seen_ids:
                    seen_ids.add(spec.id)
                    selected.append(spec)

            if unknown:
                valid_list = [s.id for s in self.specs]
                valid_str = ", ".join(valid_list) if valid_list else "(none)"
                suggestions: list[str] = []
                lower_to_canon = {s.id.lower(): s.id for s in self.specs}
                for bad in unknown:
                    matches = difflib.get_close_matches(bad.lower(), list(lower_to_canon.keys()), n=2, cutoff=0.5)
                    for m in matches:
                        canon = lower_to_canon[m]
                        if canon not in suggestions:
                            suggestions.append(canon)
                if lang == "zh":
                    hint = f"（您是否想找：{', '.join(suggestions)}？）" if suggestions else ""
                    msg = f"未知练习 ID：{', '.join(unknown)}{hint}。本章有效 ID：{valid_str}"
                else:
                    hint = f" (Did you mean: {', '.join(suggestions)}?)" if suggestions else ""
                    msg = f"Unknown exercise ID(s): {', '.join(unknown)}{hint}. Valid IDs: {valid_str}"
                parser.error(msg)
        else:
            selected = list(self.specs)

        if tier_filter is not None:
            selected = [s for s in selected if s.tier in tier_filter]

        return selected

    def format_list(
        self,
        lang: str = "zh",
        specs: Sequence[ExerciseSpec] | None = None,
    ) -> str:
        """Render a cleanly aligned bilingual table of exercise metadata."""
        rows_specs = list(self.specs if specs is None else specs)
        title = self.chapter_title(lang)
        if lang == "en":
            header_line = f"{title} ({self.chapter_id}) — Exercise Catalog ({len(rows_specs)} item(s))"
            col_headers = ("ID", "Tier", "Epistemic", "Equations", "Title")
            empty_msg = "  No exercises matched the selected filter."
        else:
            header_line = f"{title} ({self.chapter_id}) — 练习清单（共 {len(rows_specs)} 项）"
            col_headers = ("ID", "难度", "认识论层", "公式", "标题")
            empty_msg = "  没有匹配筛选条件的练习。"

        rule = "=" * max(76, _display_width(header_line))
        lines = [rule, header_line, rule]
        if not rows_specs:
            lines.append(empty_msg)
            return "\n".join(lines)

        table_rows = [
            (
                spec.id,
                spec.tier_badge(lang),
                spec.epistemic_badge(lang),
                spec.equations_text("-"),
                spec.title(lang),
            )
            for spec in rows_specs
        ]
        widths = [
            max(_display_width(col_headers[col]), max(_display_width(r[col]) for r in table_rows))
            for col in range(len(col_headers))
        ]

        header_row = " | ".join(_pad_display(col_headers[i], widths[i]) for i in range(4)) + f" | {col_headers[4]}"
        sep_row = "-+-".join("-" * widths[i] for i in range(4)) + "-+-" + ("-" * widths[4])
        lines.append(header_row)
        lines.append(sep_row)
        for row in table_rows:
            line = " | ".join(_pad_display(row[i], widths[i]) for i in range(4)) + f" | {row[4]}"
            lines.append(line)
        for spec in rows_specs:
            if spec.textbook_ids != (spec.id,):
                label = "Book" if lang == "en" else "正文"
                extra = "CLI extension" if lang == "en" else "程序扩展题"
                lines.append(f"{spec.id} → {label}: {', '.join(spec.textbook_ids) or extra}")
        return "\n".join(lines)

    def _format_list_json(
        self,
        lang: str,
        specs: Sequence[ExerciseSpec],
    ) -> dict[str, Any]:
        """Build deterministic JSON metadata payload for ``--list --json``."""
        return {
            "chapter_id": self.chapter_id,
            "title_zh": self.title_zh,
            "title_en": self.title_en,
            "lang": lang,
            "count": len(specs),
            "exercises": [
                {
                    "id": spec.id,
                    "textbook_ids": list(spec.textbook_ids),
                    "extension": not spec.textbook_ids,
                    "aliases": list(spec.aliases),
                    "kernel": spec.kernel,
                    "section": spec.section,
                    "tier": spec.tier,
                    "tier_badge": spec.tier_badge(lang),
                    "epistemic": spec.epistemic,
                    "epistemic_badge": spec.epistemic_badge(lang),
                    "equations": list(spec.equations),
                    "title_zh": spec.title_zh,
                    "title_en": spec.title_en,
                }
                for spec in specs
            ],
        }

    def format_card(
        self,
        spec: ExerciseSpec,
        result: Any,
        *,
        lang: str = "zh",
        trace: bool = False,
        captured_trace: Sequence[str] = (),
    ) -> str:
        """Render a single beginner-friendly structured exercise card."""
        title_text = spec.title(lang)
        header = f"[{spec.id}] {spec.tier_badge(lang)} {spec.epistemic_badge(lang)} {title_text}"
        lines: list[str] = [header]

        meta_parts: list[str] = []
        if spec.equations:
            eq_label = "Equations" if lang == "en" else "公式"
            meta_parts.append(f"{eq_label}: {spec.equations_text()}")
        if spec.section:
            sec_label = "Section" if lang == "en" else "小节"
            meta_parts.append(f"{sec_label}: {spec.section}")
        if spec.kernel:
            ker_label = "Kernel" if lang == "en" else "内核"
            meta_parts.append(f"{ker_label}: {spec.kernel}")
        if meta_parts:
            lines.append("  " + " | ".join(meta_parts))

        lines.append("  " + "-" * 74)

        if trace:
            trace_header = "  Trace:" if lang == "en" else "  分步追踪 (Trace):"
            lines.append(trace_header)
            non_empty_captured = [ln for ln in captured_trace if ln.strip()]
            if non_empty_captured:
                for ln in captured_trace:
                    lines.append(f"  {ln}" if ln else "")
            else:
                for ln in _synthesize_trace_lines(result):
                    lines.append(f"  {ln}")
            res_header = "  Summary:" if lang == "en" else "  结果汇总:"
            lines.append(res_header)
        elif any(ln.strip() for ln in captured_trace):
            for ln in captured_trace:
                lines.append(f"  {ln}" if ln else "")

        formatter = spec.summary_formatter(lang)
        if formatter is not None:
            body_lines = _render_custom_summary(formatter, result)
        else:
            body_lines = _format_default_summary(result)

        if trace:
            lines.extend(f"  {ln}" if ln else "" for ln in body_lines)
        else:
            lines.extend(body_lines)

        try_prompt = spec.try_it(lang)
        if try_prompt:
            prompt_label = "Try it" if lang == "en" else "试一试"
            lines.append(f"  {prompt_label}: {try_prompt}")

        return "\n".join(lines)

    def run_spec(
        self,
        spec: ExerciseSpec,
        *,
        trace: bool = False,
        lang: str = "zh",
    ) -> tuple[Any, list[str]]:
        """Execute a single ``ExerciseSpec`` and return ``(result, captured_stdout_lines)``."""
        return _invoke_exercise_fn(spec.fn, trace=trace, lang=lang)

    def run_all(
        self,
        *,
        trace: bool = False,
        lang: str = "zh",
    ) -> dict[str, Any]:
        """Execute all registered exercises silently and return ``{id: result}``.

        Designed as a drop-in backing implementation for backward-compatible
        ``run_all_experiments()`` entry points.
        """
        results: dict[str, Any] = {}
        for spec in self.specs:
            result, _ = self.run_spec(spec, trace=trace, lang=lang)
            results[spec.id] = result
        return results

    def run(self, argv: Sequence[str] | None = None) -> dict[str, Any]:
        """Parse CLI arguments, execute selected exercises, render output, and return results."""
        parser = self.build_parser()
        args = parser.parse_args(list(argv) if argv is not None else None)

        lang: str = args.lang
        tier_filter = self._parse_tier_tokens(args.tier, parser, lang)
        selected = self._resolve_selected_specs(args.exercise, tier_filter, parser, lang)

        out = self._out()

        if args.list:
            if not args.quiet:
                if args.as_json:
                    payload = self._format_list_json(lang, selected)
                    out.write(json.dumps(to_jsonable(payload), cls=ExerciseJSONEncoder, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
                else:
                    out.write(self.format_list(lang=lang, specs=selected) + "\n")
            return {}

        results: dict[str, Any] = {}
        captured_map: dict[str, list[str]] = {}
        for spec in selected:
            res, captured = self.run_spec(spec, trace=args.trace, lang=lang)
            results[spec.id] = res
            captured_map[spec.id] = captured

        if args.quiet:
            return results

        if args.as_json:
            out.write(
                json.dumps(
                    to_jsonable(results),
                    cls=ExerciseJSONEncoder,
                    allow_nan=False,
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n"
            )
            return results

        # Human-readable structured chapter report with per-exercise cards
        title = self.chapter_title(lang)
        if lang == "en":
            banner = f"{title} ({self.chapter_id}) — {len(selected)} exercise(s)"
        else:
            banner = f"{title} ({self.chapter_id}) — 共 {len(selected)} 项练习"
        rule = "=" * max(76, _display_width(banner))
        blocks: list[str] = [rule, banner, rule]

        if not selected:
            blocks.append(
                "  No exercises matched the selected filter."
                if lang == "en"
                else "  没有匹配筛选条件的练习。"
            )
        else:
            for spec in selected:
                blocks.append("")
                blocks.append(
                    self.format_card(
                        spec,
                        results[spec.id],
                        lang=lang,
                        trace=args.trace,
                        captured_trace=captured_map[spec.id],
                    )
                )
            blocks.append("")
            blocks.append(rule)
            if lang == "en":
                blocks.append(
                    f"Completed {len(selected)} exercise(s) "
                    "(Tip: --list for catalog, --exercise ID for one, --trace for steps, --json for JSON)"
                )
            else:
                blocks.append(
                    f"已完成 {len(selected)} 项练习"
                    "（提示：--list 查看清单，--exercise ID 单题运行，--trace 查看分步追踪，--json 输出 JSON）"
                )

        out.write("\n".join(blocks) + "\n")
        return results

    def main(self, argv: Sequence[str] | None = None) -> int:
        """CLI entrypoint wrapper returning exit status ``0`` on success."""
        self.run(argv)
        return 0


def run_chapter_cli(
    chapter_id: str,
    title_zh: str,
    title_en: str,
    specs: Sequence[ExerciseSpec],
    argv: Sequence[str] | None = None,
    *,
    stream: TextIO | None = None,
    err_stream: TextIO | None = None,
) -> dict[str, Any]:
    """Run the standardized chapter CLI and return the combined results dictionary.

    Parameters
    ----------
    chapter_id:
        Short identifier such as ``"ch03"`` or ``"appendix_a"``.
    title_zh:
        Chinese chapter title displayed in banners and ``--list``.
    title_en:
        English chapter title displayed when ``--lang en`` is selected.
    specs:
        Ordered sequence of :class:`ExerciseSpec` entries.
    argv:
        Explicit CLI argument sequence (pass ``[]`` for a default no-arg run in
        code/tests, or ``None`` to read ``sys.argv[1:]``).
    stream:
        Optional output stream overriding ``sys.stdout``.
    err_stream:
        Optional error stream overriding ``sys.stderr``.
    """
    cli = ChapterCLI(
        chapter_id=chapter_id,
        title_zh=title_zh,
        title_en=title_en,
        specs=specs,
        stream=stream,
        err_stream=err_stream,
    )
    return cli.run(argv)
