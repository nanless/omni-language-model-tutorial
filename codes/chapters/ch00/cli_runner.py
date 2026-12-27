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
    --mode ref|student       Execution mode: ref (default) or student workbench.
    --check-student          Verify student implementation(s) without leaking oracle numbers.
    --param KEY=VAL          Override supported experiment parameter(s) (repeatable).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, fields, is_dataclass
import difflib
from enum import Enum
import importlib
import inspect
import io
import json
import math
from pathlib import Path, PurePath
import sys
import traceback
from typing import Any, Literal, TextIO
import unicodedata

__all__ = [
    "EPISTEMIC_LABELS",
    "TIER_LABELS",
    "ChapterCLI",
    "ExerciseJSONEncoder",
    "ExerciseSpec",
    "ParamSpec",
    "StudentTaskSpec",
    "StudentTodoError",
    "format_trace_step",
    "run_chapter_cli",
    "to_jsonable",
]

EpistemicKind = Literal["exact", "mechanistic_toy", "stylized_model"]
LangCode = Literal["zh", "en"]
ModeKind = Literal["ref", "student"]
ParamKind = Literal["int", "float", "bool", "str"]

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
_VALID_MODES: tuple[str, ...] = ("ref", "student")
_VALID_PARAM_KINDS: tuple[str, ...] = ("int", "float", "bool", "str")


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
        except (TypeError, ValueError, ArithmeticError, AttributeError):
            pass
    elif not any(isinstance(x, (complex, str, bytes)) for x in head_items):
        try:
            parts.append(f"min={_format_scalar(arr.min())}")
            parts.append(f"max={_format_scalar(arr.max())}")
            parts.append(f"mean={_format_scalar(arr.mean())}")
        except (TypeError, ValueError, ArithmeticError, AttributeError):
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
# Student workbench & parameterized experiment specifications
# ---------------------------------------------------------------------------

class StudentTodoError(NotImplementedError):
    """Raised by unimplemented student fill-in functions in student workbench mode."""

    def __init__(
        self,
        todo_id: str,
        *,
        equation: str = "",
        hint_zh: str = "",
        hint_en: str = "",
        expected_contract: str = "",
    ) -> None:
        self.todo_id = str(todo_id)
        self.equation = str(equation)
        self.hint_zh = str(hint_zh)
        self.hint_en = str(hint_en)
        self.expected_contract = str(expected_contract)
        msg = f"TODO {self.todo_id}"
        if self.equation:
            msg += f" ({self.equation})"
        if self.expected_contract:
            msg += f": {self.expected_contract}"
        super().__init__(msg)


@dataclass(frozen=True)
class ParamSpec:
    """Declarative specification for a tunable ``--param KEY=VAL`` experiment parameter."""

    name: str
    kind: ParamKind
    default: Any
    min_val: float | int | None = None
    max_val: float | int | None = None
    choices: tuple[Any, ...] = ()
    desc_zh: str = ""
    desc_en: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ParamSpec.name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        if self.kind not in _VALID_PARAM_KINDS:
            raise ValueError(
                f"ParamSpec.kind for {self.name!r} must be one of {_VALID_PARAM_KINDS}, got {self.kind!r}"
            )
        if not isinstance(self.choices, tuple):
            object.__setattr__(self, "choices", tuple(self.choices))


@dataclass(frozen=True)
class StudentTaskSpec:
    """Declarative specification for a student fill-in task and/or parameterized runner."""

    id: str
    stub_file: str
    todo_fn_name: str
    fn: Callable[..., Any]
    ref_param_fn: Callable[..., Any] | None = None
    params: tuple[ParamSpec, ...] = ()
    goal_zh: str = ""
    goal_en: str = ""
    hint_zh: str = ""
    hint_en: str = ""
    rtol: float = 1e-4
    atol: float = 1e-4

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("StudentTaskSpec.id must be a non-empty string")
        object.__setattr__(self, "id", self.id.strip())
        if not callable(self.fn):
            raise TypeError(f"StudentTaskSpec.fn for {self.id!r} must be callable")
        if self.ref_param_fn is not None and not callable(self.ref_param_fn):
            raise TypeError(f"StudentTaskSpec.ref_param_fn for {self.id!r} must be callable or None")
        coerced_params = tuple(_coerce_param_spec(p) for p in self.params)
        object.__setattr__(self, "params", coerced_params)

    def goal(self, lang: str = "zh") -> str:
        """Return localized task goal text."""
        return (self.goal_en or self.goal_zh) if lang == "en" else (self.goal_zh or self.goal_en)

    def hint(self, lang: str = "zh") -> str:
        """Return localized task hint text."""
        return (self.hint_en or self.hint_zh) if lang == "en" else (self.hint_zh or self.hint_en)


def _coerce_param_spec(raw: Any) -> ParamSpec:
    """Coerce a ``ParamSpec``, mapping, or duck-typed object into ``ParamSpec``."""
    if isinstance(raw, ParamSpec):
        return raw
    if isinstance(raw, Mapping):
        return ParamSpec(
            name=str(raw["name"]),
            kind=raw["kind"],
            default=raw.get("default"),
            min_val=raw.get("min_val"),
            max_val=raw.get("max_val"),
            choices=tuple(raw.get("choices", ())),
            desc_zh=str(raw.get("desc_zh", "")),
            desc_en=str(raw.get("desc_en", "")),
        )
    return ParamSpec(
        name=str(getattr(raw, "name")),
        kind=getattr(raw, "kind"),
        default=getattr(raw, "default", None),
        min_val=getattr(raw, "min_val", None),
        max_val=getattr(raw, "max_val", None),
        choices=tuple(getattr(raw, "choices", ())),
        desc_zh=str(getattr(raw, "desc_zh", "")),
        desc_en=str(getattr(raw, "desc_en", "")),
    )


def _coerce_student_task(raw: Any, fallback_id: str) -> StudentTaskSpec:
    """Coerce a ``StudentTaskSpec``, mapping, or duck-typed object into ``StudentTaskSpec``."""
    if isinstance(raw, StudentTaskSpec):
        return raw
    if isinstance(raw, Mapping):
        return StudentTaskSpec(
            id=str(raw.get("id", fallback_id)),
            stub_file=str(raw.get("stub_file", "")),
            todo_fn_name=str(raw.get("todo_fn_name", "")),
            fn=raw["fn"],
            ref_param_fn=raw.get("ref_param_fn"),
            params=tuple(raw.get("params", ())),
            goal_zh=str(raw.get("goal_zh", "")),
            goal_en=str(raw.get("goal_en", "")),
            hint_zh=str(raw.get("hint_zh", "")),
            hint_en=str(raw.get("hint_en", "")),
            rtol=float(raw.get("rtol", 1e-4)),
            atol=float(raw.get("atol", 1e-4)),
        )
    return StudentTaskSpec(
        id=str(getattr(raw, "id", fallback_id)),
        stub_file=str(getattr(raw, "stub_file", "")),
        todo_fn_name=str(getattr(raw, "todo_fn_name", "")),
        fn=getattr(raw, "fn"),
        ref_param_fn=getattr(raw, "ref_param_fn", None),
        params=tuple(getattr(raw, "params", ())),
        goal_zh=str(getattr(raw, "goal_zh", "")),
        goal_en=str(getattr(raw, "goal_en", "")),
        hint_zh=str(getattr(raw, "hint_zh", "")),
        hint_en=str(getattr(raw, "hint_en", "")),
        rtol=float(getattr(raw, "rtol", 1e-4)),
        atol=float(getattr(raw, "atol", 1e-4)),
    )


def _explicit_mode_ref(raw_argv: Sequence[str]) -> bool:
    """Return True if ``--mode ref`` or ``--mode=ref`` was explicitly passed in argv."""
    for idx, tok in enumerate(raw_argv):
        if tok == "--":
            break
        if tok == "--mode=ref":
            return True
        if tok == "--mode" and idx + 1 < len(raw_argv) and raw_argv[idx + 1] == "ref":
            return True
    return False


def _normalize_tb_path(filename: str, stub_file: str = "") -> str:
    """Format a traceback filename as a clean repo-relative path when possible."""
    norm_path = filename.replace("\\", "/")
    if stub_file:
        norm_stub = stub_file.replace("\\", "/").lstrip("./")
        if norm_stub and (norm_path == norm_stub or norm_path.endswith("/" + norm_stub)):
            return norm_stub
    marker = "codes/chapters/"
    idx = norm_path.find(marker)
    if idx != -1:
        return norm_path[idx:]
    return norm_path


def _extract_runtime_error_details(exc: BaseException, stub_file: str = "") -> dict[str, Any]:
    """Extract full exception message and frame location without raw multi-line tracebacks."""
    details: dict[str, Any] = {"error": f"{type(exc).__name__}: {exc}"}
    frames = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ is not None else []
    if not frames:
        return details

    norm_stub = stub_file.replace("\\", "/").lstrip("./") if stub_file else ""
    stub_frame: traceback.FrameSummary | None = None
    for frame in reversed(frames):
        norm_fn = frame.filename.replace("\\", "/")
        if norm_stub and (norm_fn == norm_stub or norm_fn.endswith("/" + norm_stub)):
            stub_frame = frame
            break
        if norm_fn == "student/stubs.py" or norm_fn.endswith("/student/stubs.py"):
            stub_frame = frame
            break

    inner_frame = frames[-1]
    primary = stub_frame if stub_frame is not None else inner_frame
    primary_file = _normalize_tb_path(primary.filename, stub_file)
    details["error_file"] = primary_file
    if primary.lineno is not None:
        details["error_line"] = primary.lineno
        details["error_location"] = f"{primary_file}:{primary.lineno}"
    else:
        details["error_location"] = primary_file
    primary_source = (primary.line or "").strip()
    if primary_source:
        details["error_source"] = primary_source

    if stub_frame is not None and inner_frame is not stub_frame:
        inner_file = _normalize_tb_path(inner_frame.filename, stub_file)
        inner_loc = f"{inner_file}:{inner_frame.lineno}" if inner_frame.lineno is not None else inner_file
        details["error_inner_location"] = inner_loc
        inner_source = (inner_frame.line or "").strip()
        if inner_source:
            details["error_inner_source"] = inner_source

    return details


def _format_param_cli_literal(val: Any, kind: ParamKind) -> str:
    """Format a validated ParamSpec value into a clean CLI literal for ``--param KEY=VAL``."""
    if kind == "bool":
        return "true" if bool(val) else "false"
    if kind == "int":
        return str(int(val))
    if kind == "float":
        return _format_float(float(val))
    return str(val)


def _pick_example_param_value(spec: ParamSpec, *, prefer_alt: bool = True) -> str:
    """Choose a guaranteed-valid CLI example value for *spec* (preferring a non-default value)."""
    default = spec.default
    if not prefer_alt:
        return _format_param_cli_literal(default, spec.kind)

    if spec.kind == "bool":
        return _format_param_cli_literal(not bool(default), "bool")

    if spec.choices:
        for choice in spec.choices:
            if choice != default:
                return _format_param_cli_literal(choice, spec.kind)
        return _format_param_cli_literal(spec.choices[0], spec.kind)

    if spec.kind == "int":
        d = int(default)
        lo = int(spec.min_val) if spec.min_val is not None else None
        hi = int(spec.max_val) if spec.max_val is not None else None
        candidates: list[int] = [
            int(round(d * 1.5)),
            d * 2,
            d + 1,
            int(round(d * 0.5)),
            d - 1,
        ]
        if lo is not None and hi is not None:
            candidates.extend([(lo + hi) // 2, hi, lo])
        elif hi is not None:
            candidates.append(hi)
        elif lo is not None:
            candidates.append(lo)
        for cand in candidates:
            if cand == d:
                continue
            if lo is not None and cand < lo:
                continue
            if hi is not None and cand > hi:
                continue
            return str(cand)
        return str(d)

    if spec.kind == "float":
        d = float(default)
        lo = float(spec.min_val) if spec.min_val is not None else None
        hi = float(spec.max_val) if spec.max_val is not None else None
        candidates_f: list[float] = []
        if d != 0.0:
            candidates_f.extend([round(d * 1.5, 4), round(d * 0.5, 4), round(d * 2.0, 4)])
        else:
            candidates_f.extend([0.5, 1.0, 0.25])
        if lo is not None and hi is not None:
            candidates_f.extend([round((lo + hi) * 0.5, 4), round(lo + (hi - lo) * 0.25, 4), hi, lo])
        elif hi is not None:
            candidates_f.append(hi)
        elif lo is not None:
            candidates_f.append(lo)
        for cand_f in candidates_f:
            if not math.isfinite(cand_f) or math.isclose(cand_f, d, rel_tol=1e-9, abs_tol=1e-12):
                continue
            if lo is not None and cand_f < lo:
                continue
            if hi is not None and cand_f > hi:
                continue
            return _format_float(cand_f)
        return _format_float(d)

    return str(default)


def _build_param_cli_command(spec_id: str, params: Sequence[ParamSpec]) -> str:
    """Build a copy-pasteable ``omni_lab.py`` command exposing every registered ``ParamSpec``."""
    parts = [".venv/bin/python", "scripts/omni_lab.py", "run", spec_id]
    for idx, pspec in enumerate(params):
        val_lit = _pick_example_param_value(pspec, prefer_alt=(idx == 0))
        parts.extend(["--param", f"{pspec.name}={val_lit}"])
    parts.append("--trace")
    return " ".join(parts)


def _parse_param_value(raw_val: str, spec: ParamSpec, lang: str) -> Any:
    """Parse and validate a single ``KEY=VAL`` string according to ``ParamSpec``."""
    stripped = raw_val.strip()
    if spec.kind == "int":
        if stripped.lower() in ("true", "false"):
            raise ValueError(
                f"参数 {spec.name} 需要整数 (int)，收到布尔值 {raw_val!r}。"
                if lang == "zh"
                else f"Parameter {spec.name} expects an int, got boolean {raw_val!r}."
            )
        try:
            # Reject floats like "1.5" or "1.0"
            if any(ch in stripped for ch in (".", "e", "E", "_")):
                raise ValueError("float literal")
            val: Any = int(stripped, 10)
        except ValueError as exc:
            raise ValueError(
                f"参数 {spec.name} 需要整数 (int)，无法解析 {raw_val!r}。"
                if lang == "zh"
                else f"Parameter {spec.name} expects an int, cannot parse {raw_val!r}."
            ) from exc
    elif spec.kind == "float":
        try:
            if "_" in stripped:
                raise ValueError("underscore literal")
            val = float(stripped)
        except ValueError as exc:
            raise ValueError(
                f"参数 {spec.name} 需要浮点数 (float)，无法解析 {raw_val!r}。"
                if lang == "zh"
                else f"Parameter {spec.name} expects a float, cannot parse {raw_val!r}."
            ) from exc
        if not math.isfinite(val):
            raise ValueError(
                f"参数 {spec.name} 必须是有限浮点数，不能为 {raw_val!r}。"
                if lang == "zh"
                else f"Parameter {spec.name} must be a finite float, got {raw_val!r}."
            )
    elif spec.kind == "bool":
        lowered = stripped.lower()
        if lowered in ("true", "1"):
            val = True
        elif lowered in ("false", "0"):
            val = False
        else:
            raise ValueError(
                f"参数 {spec.name} 需要布尔值 (true/false/1/0)，收到 {raw_val!r}。"
                if lang == "zh"
                else f"Parameter {spec.name} expects a bool (true/false/1/0), got {raw_val!r}."
            )
    else:
        val = raw_val

    if spec.kind in ("int", "float"):
        if spec.min_val is not None and val < spec.min_val:
            raise ValueError(
                f"参数 {spec.name}={val!r} 小于最小值 {spec.min_val!r}。"
                if lang == "zh"
                else f"Parameter {spec.name}={val!r} is below minimum {spec.min_val!r}."
            )
        if spec.max_val is not None and val > spec.max_val:
            raise ValueError(
                f"参数 {spec.name}={val!r} 大于最大值 {spec.max_val!r}。"
                if lang == "zh"
                else f"Parameter {spec.name}={val!r} exceeds maximum {spec.max_val!r}."
            )

    if spec.choices and val not in spec.choices:
        choices_str = ", ".join(repr(c) for c in spec.choices)
        raise ValueError(
            f"参数 {spec.name}={val!r} 不在允许选项 [{choices_str}] 中。"
            if lang == "zh"
            else f"Parameter {spec.name}={val!r} is not in allowed choices [{choices_str}]."
        )

    return val


# ---------------------------------------------------------------------------
# Zero-leakage redacted oracle comparison helpers
# ---------------------------------------------------------------------------

def _find_non_finite(obj: Any, path: str = "$") -> str | None:
    """Return the first JSON-like path containing NaN or Inf, or None if all finite."""
    if obj is None:
        return None
    if _is_numpy_scalar(obj):
        return _find_non_finite(obj.item(), path=path)
    if _is_numpy_array(obj):
        return _find_non_finite(obj.tolist(), path=path)
    if isinstance(obj, Enum):
        return _find_non_finite(obj.value, path=path)
    if isinstance(obj, bool):
        return None
    if isinstance(obj, float):
        return path if not math.isfinite(obj) else None
    if isinstance(obj, complex):
        if not math.isfinite(obj.real):
            return f"{path}.real"
        if not math.isfinite(obj.imag):
            return f"{path}.imag"
        return None
    if isinstance(obj, (int, str, bytes, bytearray, PurePath)):
        return None
    if is_dataclass(obj) and not isinstance(obj, type):
        for f in fields(obj):
            hit = _find_non_finite(getattr(obj, f.name), path=f"{path}.{f.name}")
            if hit is not None:
                return hit
        return None
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            hit = _find_non_finite(v, path=f"{path}.{_coerce_json_key(k)}")
            if hit is not None:
                return hit
        return None
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            hit = _find_non_finite(item, path=f"{path}[{idx}]")
            if hit is not None:
                return hit
        return None
    if isinstance(obj, (set, frozenset)):
        ordered = sorted(obj, key=lambda item: (type(item).__name__, str(item)))
        for idx, item in enumerate(ordered):
            hit = _find_non_finite(item, path=f"{path}[{idx}]")
            if hit is not None:
                return hit
        return None
    return None


def _coarse_err_tier(err: float) -> str:
    """Map an absolute numerical error to a coarse magnitude bucket (zero oracle leakage)."""
    if err > 1e-1:
        return "|err| > 1e-1"
    if err > 1e-3:
        return "1e-3 < |err| <= 1e-1"
    return "tol < |err| <= 1e-3"


def _normalize_for_compare(obj: Any) -> Any:
    """Unwrap NumPy scalars/dataclasses/Enums/PurePaths while keeping array shapes intact."""
    if _is_numpy_scalar(obj):
        return _normalize_for_compare(obj.item())
    if isinstance(obj, Enum):
        return _normalize_for_compare(obj.value)
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _normalize_for_compare(getattr(obj, f.name)) for f in fields(obj)}
    return obj


def _compare_values_redacted(
    stu_raw: Any,
    ref_raw: Any,
    *,
    rtol: float,
    atol: float,
    lang: str,
    path: str = "$",
    shape_issues: list[str] | None = None,
    value_issues: list[str] | None = None,
    max_issues: int = 5,
) -> tuple[list[str], list[str]]:
    """Recursively compare student output against reference without leaking oracle values."""
    if shape_issues is None:
        shape_issues = []
    if value_issues is None:
        value_issues = []

    if len(shape_issues) >= max_issues and len(value_issues) >= max_issues:
        return shape_issues, value_issues

    stu = _normalize_for_compare(stu_raw)
    ref = _normalize_for_compare(ref_raw)

    # Array handling (preserve shape checks before unwrapping to list)
    stu_is_arr = _is_numpy_array(stu)
    ref_is_arr = _is_numpy_array(ref)
    if stu_is_arr and ref_is_arr:
        s_shape = tuple(int(d) for d in stu.shape)
        r_shape = tuple(int(d) for d in ref.shape)
        if s_shape != r_shape:
            if len(shape_issues) < max_issues:
                msg = (
                    f"{path}: 期望形状 {r_shape}，实际 {s_shape}"
                    if lang == "zh"
                    else f"{path}: expected shape {r_shape}, got {s_shape}"
                )
                shape_issues.append(msg)
            return shape_issues, value_issues
        return _compare_values_redacted(
            stu.tolist(), ref.tolist(), rtol=rtol, atol=atol, lang=lang, path=path,
            shape_issues=shape_issues, value_issues=value_issues, max_issues=max_issues,
        )
    if stu_is_arr:
        stu = stu.tolist()
    if ref_is_arr:
        ref = ref.tolist()

    if ref is None or stu is None:
        if ref is not stu:
            if len(shape_issues) < max_issues:
                msg = (
                    f"{path}: 类型不匹配（期望 {type(ref).__name__}，实际 {type(stu).__name__}）"
                    if lang == "zh"
                    else f"{path}: type mismatch (expected {type(ref).__name__}, got {type(stu).__name__})"
                )
                shape_issues.append(msg)
        return shape_issues, value_issues

    # Mappings
    if isinstance(ref, Mapping):
        if not isinstance(stu, Mapping):
            if len(shape_issues) < max_issues:
                msg = (
                    f"{path}: 期望映射 (dict/dataclass)，实际 {type(stu).__name__}"
                    if lang == "zh"
                    else f"{path}: expected mapping, got {type(stu).__name__}"
                )
                shape_issues.append(msg)
            return shape_issues, value_issues
        ref_map = {_coerce_json_key(k): v for k, v in ref.items()}
        stu_map = {_coerce_json_key(k): v for k, v in stu.items()}
        missing = sorted((str(k) for k in ref_map if k not in stu_map))
        extra = sorted((str(k) for k in stu_map if k not in ref_map))
        if missing and len(shape_issues) < max_issues:
            shape_issues.append(
                f"{path}: 缺少键 {missing}" if lang == "zh" else f"{path}: missing keys: {missing}"
            )
        if extra and len(shape_issues) < max_issues:
            shape_issues.append(
                f"{path}: 多出键 {extra}" if lang == "zh" else f"{path}: unexpected keys: {extra}"
            )
        for k, r_val in ref_map.items():
            if k in stu_map:
                _compare_values_redacted(
                    stu_map[k], r_val, rtol=rtol, atol=atol, lang=lang, path=f"{path}.{k}",
                    shape_issues=shape_issues, value_issues=value_issues, max_issues=max_issues,
                )
        return shape_issues, value_issues

    # Sequences (list / tuple)
    if isinstance(ref, (list, tuple)):
        if not isinstance(stu, (list, tuple)):
            if len(shape_issues) < max_issues:
                msg = (
                    f"{path}: 期望序列 (list/tuple)，实际 {type(stu).__name__}"
                    if lang == "zh"
                    else f"{path}: expected sequence, got {type(stu).__name__}"
                )
                shape_issues.append(msg)
            return shape_issues, value_issues
        if len(stu) != len(ref):
            if len(shape_issues) < max_issues:
                msg = (
                    f"{path}: 期望长度 {len(ref)}，实际 {len(stu)}"
                    if lang == "zh"
                    else f"{path}: expected length {len(ref)}, got {len(stu)}"
                )
                shape_issues.append(msg)
            return shape_issues, value_issues
        for idx, (s_item, r_item) in enumerate(zip(stu, ref)):
            _compare_values_redacted(
                s_item, r_item, rtol=rtol, atol=atol, lang=lang, path=f"{path}[{idx}]",
                shape_issues=shape_issues, value_issues=value_issues, max_issues=max_issues,
            )
        return shape_issues, value_issues

    # Sets
    if isinstance(ref, (set, frozenset)):
        if not isinstance(stu, (set, frozenset)):
            if len(shape_issues) < max_issues:
                msg = (
                    f"{path}: 期望集合 (set)，实际 {type(stu).__name__}"
                    if lang == "zh"
                    else f"{path}: expected set, got {type(stu).__name__}"
                )
                shape_issues.append(msg)
            return shape_issues, value_issues
        if len(stu) != len(ref):
            if len(shape_issues) < max_issues:
                msg = (
                    f"{path}: 期望集合大小 {len(ref)}，实际 {len(stu)}"
                    if lang == "zh"
                    else f"{path}: expected set size {len(ref)}, got {len(stu)}"
                )
                shape_issues.append(msg)
            return shape_issues, value_issues
        if stu != ref and len(value_issues) < max_issues:
            value_issues.append(f"{path}: value mismatch")
        return shape_issues, value_issues

    # Bool must not be conflated with int
    if isinstance(ref, bool) or isinstance(stu, bool):
        if type(ref) is not type(stu):
            if len(shape_issues) < max_issues:
                msg = (
                    f"{path}: 类型不匹配（期望 {type(ref).__name__}，实际 {type(stu).__name__}）"
                    if lang == "zh"
                    else f"{path}: type mismatch (expected {type(ref).__name__}, got {type(stu).__name__})"
                )
                shape_issues.append(msg)
        elif stu != ref and len(value_issues) < max_issues:
            value_issues.append(
                f"{path}: 布尔值不匹配" if lang == "zh" else f"{path}: boolean mismatch"
            )
        return shape_issues, value_issues

    # Real numbers (int / float)
    if isinstance(ref, (int, float)) and isinstance(stu, (int, float)):
        s_f = float(stu)
        r_f = float(ref)
        err = abs(s_f - r_f)
        tol = atol + rtol * abs(r_f)
        if err > tol and len(value_issues) < max_issues:
            tier = _coarse_err_tier(err)
            sign_mismatch = (s_f > 0 and r_f < 0) or (s_f < 0 and r_f > 0)
            sign_note = ""
            if sign_mismatch:
                sign_note = "（符号相反）" if lang == "zh" else " (sign mismatch)"
            value_issues.append(f"{path}: {tier}{sign_note}")
        return shape_issues, value_issues

    # Complex numbers
    if isinstance(ref, complex) and isinstance(stu, complex):
        _compare_values_redacted(
            stu.real, ref.real, rtol=rtol, atol=atol, lang=lang, path=f"{path}.real",
            shape_issues=shape_issues, value_issues=value_issues, max_issues=max_issues,
        )
        _compare_values_redacted(
            stu.imag, ref.imag, rtol=rtol, atol=atol, lang=lang, path=f"{path}.imag",
            shape_issues=shape_issues, value_issues=value_issues, max_issues=max_issues,
        )
        return shape_issues, value_issues

    # Strings / bytes
    if type(ref) is not type(stu):
        if len(shape_issues) < max_issues:
            msg = (
                f"{path}: 类型不匹配（期望 {type(ref).__name__}，实际 {type(stu).__name__}）"
                if lang == "zh"
                else f"{path}: type mismatch (expected {type(ref).__name__}, got {type(stu).__name__})"
            )
            shape_issues.append(msg)
        return shape_issues, value_issues

    if stu != ref and len(value_issues) < max_issues:
        value_issues.append(f"{path}: 值不匹配" if lang == "zh" else f"{path}: value mismatch")
    return shape_issues, value_issues


def _compare_student_to_ref(
    stu_res: Any,
    ref_res: Any,
    *,
    rtol: float,
    atol: float,
    lang: str,
) -> tuple[str, list[str]]:
    """Compare student output against reference oracle with strict zero-leakage redaction."""
    bad_path = _find_non_finite(stu_res)
    if bad_path is not None:
        msg = (
            f"{bad_path}: 检测到非有限数值 (NaN/Inf)"
            if lang == "zh"
            else f"{bad_path}: non-finite value (NaN/Inf) detected"
        )
        return "NON_FINITE", [msg]

    shape_issues, value_issues = _compare_values_redacted(
        stu_res, ref_res, rtol=rtol, atol=atol, lang=lang
    )
    if shape_issues:
        return "SHAPE_MISMATCH", shape_issues
    if value_issues:
        return "VALUE_MISMATCH", value_issues
    return "PASS", []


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
        if self.id in {"E11-09", "E11-10", "E11-11", "E11-12"}:
            return ()  # Additional lab-only exercises
        if self.id.startswith("E22-"):
            # Appendix B has four paired cards and four single-case cards.
            groups = ((1, 2), (3, 4), (5, 6), (7, 8), (9,), (10,), (11,), (12,))
            for number, cases in enumerate(groups, 1):
                if self.id == f"E22-{number:02d}":
                    return tuple(f"E22-{case:02d}" for case in cases)
        if self.id.startswith("23."):
            return tuple(alias for alias in self.aliases if alias.startswith("E23-"))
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
    params: Mapping[str, Any] | None = None,
) -> tuple[Any, list[str]]:
    """Invoke *fn*, passing ``trace``/``lang``/``params`` only when accepted, capturing stdout."""
    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None

    if sig is not None:
        fn_params = sig.parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in fn_params.values())
        trace_param = fn_params.get("trace")
        if (
            trace_param is not None
            and trace_param.kind is not inspect.Parameter.POSITIONAL_ONLY
        ) or (has_var_kw and params is None):
            kwargs["trace"] = trace
        lang_param = fn_params.get("lang")
        if lang_param is not None and lang_param.kind is not inspect.Parameter.POSITIONAL_ONLY:
            kwargs["lang"] = lang
        if params is not None:
            params_arg = fn_params.get("params")
            if params_arg is not None and params_arg.kind is not inspect.Parameter.POSITIONAL_ONLY:
                kwargs["params"] = dict(params)
            else:
                for pk, pv in params.items():
                    p_obj = fn_params.get(pk)
                    if (
                        p_obj is not None and p_obj.kind is not inspect.Parameter.POSITIONAL_ONLY
                    ) or has_var_kw:
                        kwargs[pk] = pv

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
        student_tasks: Mapping[str, StudentTaskSpec] | None = None,
    ) -> None:
        if not isinstance(chapter_id, str) or not chapter_id.strip():
            raise ValueError("chapter_id must be a non-empty string")
        self.chapter_id = chapter_id.strip()
        self.title_zh = title_zh
        self.title_en = title_en
        self._stream = stream
        self._err_stream = err_stream
        self._student_tasks_override: dict[str, StudentTaskSpec] | None = (
            {str(k): _coerce_student_task(v, str(k)) for k, v in student_tasks.items()}
            if student_tasks is not None
            else None
        )
        self._loaded_student_tasks: dict[str, StudentTaskSpec] | None = None
        self.last_exit_code: int = 0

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

    @property
    def student_tasks(self) -> dict[str, StudentTaskSpec]:
        """Return active ``STUDENT_TASKS`` registry mapped by canonical exercise ID."""
        return self._get_student_tasks()

    @student_tasks.setter
    def student_tasks(
        self,
        value: Mapping[str, StudentTaskSpec] | Sequence[StudentTaskSpec] | None,
    ) -> None:
        if value is None:
            self._student_tasks_override = None
            self._loaded_student_tasks = None
        elif isinstance(value, Mapping):
            self._student_tasks_override = {
                str(k): _coerce_student_task(v, str(k)) for k, v in value.items()
            }
        else:
            self._student_tasks_override = {
                str(getattr(v, "id")): _coerce_student_task(v, str(getattr(v, "id")))
                for v in value
            }

    def _get_student_tasks(self) -> dict[str, StudentTaskSpec]:
        """Lazily load ``STUDENT_TASKS`` from ``codes.chapters.<chapter_id>.student``."""
        if self._student_tasks_override is not None:
            return self._student_tasks_override
        if self._loaded_student_tasks is not None:
            return self._loaded_student_tasks
        mod_name = f"codes.chapters.{self.chapter_id}.student"
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            missing_allowed = {
                mod_name,
                f"codes.chapters.{self.chapter_id}",
                "codes.chapters",
                "codes",
            }
            if exc.name in missing_allowed:
                self._loaded_student_tasks = {}
                return self._loaded_student_tasks
            raise
        raw_tasks = getattr(mod, "STUDENT_TASKS", {})
        if not isinstance(raw_tasks, Mapping):
            self._loaded_student_tasks = {}
            return self._loaded_student_tasks
        self._loaded_student_tasks = {
            str(k): _coerce_student_task(v, str(k)) for k, v in raw_tasks.items()
        }
        return self._loaded_student_tasks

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
        parser.add_argument(
            "--mode",
            choices=_VALID_MODES,
            default="ref",
            help="Execution mode: ref (canonical reference solutions, default) or student (bypass fill-in workbench).",
        )
        parser.add_argument(
            "--check-student",
            action="store_true",
            help="Verify student fill-in implementation(s) against redacted reference contract without leaking oracle numbers (implies --mode student if --mode is omitted).",
        )
        parser.add_argument(
            "--param",
            action="append",
            metavar="KEY=VAL",
            help="Override supported experiment parameter(s) as KEY=VAL (repeatable).",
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

    def _parse_raw_params(
        self,
        raw_params: Sequence[str] | None,
        parser: argparse.ArgumentParser,
        lang: str,
    ) -> list[tuple[str, str]]:
        """Parse raw ``KEY=VAL`` pairs without splitting values on commas."""
        if not raw_params:
            return []
        parsed: list[tuple[str, str]] = []
        for entry in raw_params:
            if "=" not in entry:
                msg = (
                    f"无效的 --param 参数 {entry!r}：必须使用 KEY=VAL 格式。"
                    if lang == "zh"
                    else f"Invalid --param argument {entry!r}: expected KEY=VAL format."
                )
                parser.error(msg)
            key, val = entry.split("=", 1)
            key = key.strip()
            if not key or not val.strip():
                msg = (
                    f"无效的 --param 参数 {entry!r}：KEY 和 VAL 均不能为空。"
                    if lang == "zh"
                    else f"Invalid --param argument {entry!r}: neither KEY nor VAL may be empty."
                )
                parser.error(msg)
            parsed.append((key, val))
        return parsed

    def _resolve_params_by_exercise(
        self,
        raw_pairs: Sequence[tuple[str, str]],
        selected: Sequence[ExerciseSpec],
        student_tasks: Mapping[str, StudentTaskSpec],
        mode: str,
        parser: argparse.ArgumentParser,
        lang: str,
    ) -> dict[str, dict[str, Any]]:
        """Validate ``--param KEY=VAL`` against ``ParamSpec``s and return per-exercise param dicts."""
        resolved_by_id: dict[str, dict[str, Any]] = {}
        for spec in selected:
            task = student_tasks.get(spec.id)
            if task is not None and task.params:
                resolved_by_id[spec.id] = {p.name: p.default for p in task.params}

        if not raw_pairs:
            return resolved_by_id

        # Build chapter-wide param index for helpful error messages
        chapter_param_map: dict[str, list[str]] = {}
        for tid, task in student_tasks.items():
            for p in task.params:
                chapter_param_map.setdefault(p.name, []).append(tid)

        # Selected exercises param index
        selected_param_specs: dict[str, list[tuple[str, ParamSpec]]] = {}
        for spec in selected:
            task = student_tasks.get(spec.id)
            if task is None:
                continue
            for p in task.params:
                selected_param_specs.setdefault(p.name, []).append((spec.id, p))

        for key, raw_val in raw_pairs:
            targets = selected_param_specs.get(key)
            if not targets:
                if chapter_param_map:
                    avail = ", ".join(
                        f"{pname} ({', '.join(ex_ids)})"
                        for pname, ex_ids in sorted(chapter_param_map.items())
                    )
                    msg = (
                        f"所选练习不支持参数 --param {key!r}。本章可用参数：{avail}"
                        if lang == "zh"
                        else f"Selected exercise(s) do not support --param {key!r}. Available in {self.chapter_id}: {avail}"
                    )
                else:
                    msg = (
                        f"本章 ({self.chapter_id}) 当前没有支持 --param 参数化的练习（收到 {key!r}）。"
                        if lang == "zh"
                        else f"Chapter {self.chapter_id} has no parameterized exercises supporting --param (got {key!r})."
                    )
                parser.error(msg)
            for ex_id, pspec in targets:
                try:
                    parsed_val = _parse_param_value(raw_val, pspec, lang)
                except ValueError as exc:
                    parser.error(str(exc))
                resolved_by_id.setdefault(ex_id, {})[key] = parsed_val

        # In ref mode with --param, every selected exercise must have ref_param_fn
        if mode == "ref":
            unsupported = [
                s.id for s in selected
                if s.id not in student_tasks or student_tasks[s.id].ref_param_fn is None
            ]
            if unsupported:
                param_exercises = sorted(
                    tid for tid, t in student_tasks.items() if t.ref_param_fn is not None and t.params
                )
                ex_list = ", ".join(param_exercises) if param_exercises else "(none)"
                bad_list = ", ".join(unsupported)
                msg = (
                    f"参考模式下以下练习不支持 --param：{bad_list}。支持参数化的练习：{ex_list}"
                    if lang == "zh"
                    else f"In ref mode, the following exercise(s) do not support --param: {bad_list}. Parameterized exercises: {ex_list}"
                )
                parser.error(msg)

        return resolved_by_id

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

    def _format_student_list(
        self,
        lang: str,
        specs: Sequence[ExerciseSpec],
        student_tasks: Mapping[str, StudentTaskSpec],
    ) -> str:
        """Render an aligned table of student workbench tasks."""
        title = self.chapter_title(lang)
        if lang == "en":
            header_line = f"{title} ({self.chapter_id}) — Student Tasks ({len(specs)} item(s))"
            col_headers = ("ID", "Tier", "Target Function", "Params", "Title")
            empty_msg = "  No student tasks available for the selected filter."
        else:
            header_line = f"{title} ({self.chapter_id}) — 学生实验任务（共 {len(specs)} 项）"
            col_headers = ("ID", "难度", "目标函数", "参数", "标题")
            empty_msg = "  当前筛选条件下没有学生实验任务。"

        rule = "=" * max(76, _display_width(header_line))
        lines = [rule, header_line, rule]
        if not specs:
            lines.append(empty_msg)
            return "\n".join(lines)

        table_rows: list[tuple[str, str, str, str, str]] = []
        for spec in specs:
            task = student_tasks.get(spec.id)
            if task is not None:
                target = f"{task.stub_file}::{task.todo_fn_name}" if task.stub_file else task.todo_fn_name
                params_str = ", ".join(p.name for p in task.params) if task.params else "-"
            else:
                target = "-"
                params_str = "-"
            table_rows.append(
                (spec.id, spec.tier_badge(lang), target, params_str, spec.title(lang))
            )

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

    def _format_student_list_json(
        self,
        lang: str,
        specs: Sequence[ExerciseSpec],
        student_tasks: Mapping[str, StudentTaskSpec],
    ) -> dict[str, Any]:
        """Build deterministic JSON metadata payload for ``--mode student --list --json``."""
        items: list[dict[str, Any]] = []
        for spec in specs:
            task = student_tasks.get(spec.id)
            target = (
                f"{task.stub_file}::{task.todo_fn_name}"
                if task is not None and task.stub_file
                else (task.todo_fn_name if task is not None else "")
            )
            items.append(
                {
                    "id": spec.id,
                    "tier": spec.tier,
                    "tier_badge": spec.tier_badge(lang),
                    "target_function": target,
                    "stub_file": task.stub_file if task is not None else "",
                    "todo_fn": task.todo_fn_name if task is not None else "",
                    "params": [
                        {
                            "name": p.name,
                            "kind": p.kind,
                            "default": p.default,
                            "min_val": p.min_val,
                            "max_val": p.max_val,
                            "choices": list(p.choices),
                        }
                        for p in (task.params if task is not None else ())
                    ],
                    "equations": list(spec.equations),
                    "title": spec.title(lang),
                }
            )
        return {
            "chapter_id": self.chapter_id,
            "mode": "student",
            "title": self.chapter_title(lang),
            "lang": lang,
            "count": len(items),
            "tasks": items,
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

        task = self._get_student_tasks().get(spec.id)
        if task is not None and task.params and task.ref_param_fn is not None:
            run_label = "Try running" if lang == "en" else "可直接运行"
            cmd_str = _build_param_cli_command(spec.id, task.params)
            lines.append(f"  {run_label}: {cmd_str}")

        return "\n".join(lines)

    def _format_student_card(
        self,
        spec: ExerciseSpec,
        record: Mapping[str, Any],
        *,
        lang: str = "zh",
        trace: bool = False,
        captured_trace: Sequence[str] = (),
    ) -> str:
        """Render a redacted student workbench / check-student status card."""
        status = str(record.get("status", "UNKNOWN"))
        header = f"[{spec.id}] [{status}] {spec.tier_badge(lang)} {spec.title(lang)}"
        lines: list[str] = [header]

        stub_file = record.get("stub_file")
        todo_fn = record.get("todo_fn")
        if stub_file or todo_fn:
            target = f"{stub_file}::{todo_fn}" if stub_file else str(todo_fn)
            target_label = "Target" if lang == "en" else "目标函数"
            lines.append(f"  {target_label}: {target}")
        if spec.equations:
            eq_label = "Equations" if lang == "en" else "公式"
            lines.append(f"  {eq_label}: {spec.equations_text()}")

        lines.append("  " + "-" * 74)

        if trace and any(ln.strip() for ln in captured_trace):
            trace_header = "  Trace:" if lang == "en" else "  分步追踪 (Trace):"
            lines.append(trace_header)
            for ln in captured_trace:
                lines.append(f"  {ln}" if ln else "")

        if status == "PASS":
            lines.append(
                "  PASS: All checked outputs matched the reference contract."
                if lang == "en"
                else "  PASS：所有检查项均通过参考契约验证。"
            )
        elif status == "INCOMPLETE":
            if record.get("expected_contract"):
                lbl = "Expected contract" if lang == "en" else "期望契约"
                lines.append(f"  {lbl}: {record['expected_contract']}")
            if record.get("hint"):
                lbl = "Hint" if lang == "en" else "提示"
                lines.append(f"  {lbl}: {record['hint']}")
        elif status == "NO_STUDENT_STUB":
            if record.get("message"):
                lines.append(f"  {record['message']}")
            avail = record.get("available_student_tasks") or []
            if avail:
                lbl = "Available student tasks" if lang == "en" else "可用学生任务"
                lines.append(f"  {lbl}: {', '.join(avail)}")
        elif status == "RUNTIME_ERROR":
            if record.get("error"):
                lbl = "Error" if lang == "en" else "错误"
                lines.append(f"  {lbl}: {record['error']}")
            if record.get("error_location"):
                lbl = "Location" if lang == "en" else "位置"
                loc_str = str(record["error_location"])
                if record.get("error_line") is not None:
                    loc_str = f"{loc_str} (line {record['error_line']})"
                lines.append(f"  {lbl}: {loc_str}")
            if record.get("error_source"):
                lbl = "Source" if lang == "en" else "代码"
                lines.append(f"  {lbl}: {record['error_source']}")
            if record.get("error_inner_location"):
                lbl = "Raised at" if lang == "en" else "抛出位置"
                inner_str = str(record["error_inner_location"])
                if record.get("error_inner_source"):
                    inner_str = f"{inner_str} ({record['error_inner_source']})"
                lines.append(f"  {lbl}: {inner_str}")
            if record.get("hint"):
                lbl = "Hint" if lang == "en" else "提示"
                lines.append(f"  {lbl}: {record['hint']}")
        elif status in ("SHAPE_MISMATCH", "NON_FINITE", "VALUE_MISMATCH"):
            issues = record.get("issues") or []
            for issue in issues:
                lines.append(f"  - {issue}")
            if record.get("hint"):
                lbl = "Hint" if lang == "en" else "提示"
                lines.append(f"  {lbl}: {record['hint']}")
        elif "result" in record:
            lines.extend(_format_default_summary(record["result"]))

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

    def _run_student_mode(
        self,
        *,
        selected: Sequence[ExerciseSpec],
        student_tasks: Mapping[str, StudentTaskSpec],
        resolved_params: Mapping[str, dict[str, Any]],
        has_user_params: bool,
        check_student: bool,
        lang: str,
        trace: bool,
        as_json: bool,
        quiet: bool,
        out: TextIO,
    ) -> dict[str, Any]:
        records: dict[str, Any] = {}
        captured_map: dict[str, list[str]] = {}

        for spec in selected:
            task = student_tasks.get(spec.id)
            if task is None:
                avail = list(student_tasks.keys())
                msg = (
                    f"No student stub is registered for {spec.id} in {self.chapter_id}."
                    if lang == "en"
                    else f"本章 ({self.chapter_id}) 中练习 {spec.id} 尚未提供学生填空模板。"
                )
                records[spec.id] = {
                    "status": "NO_STUDENT_STUB",
                    "exercise_id": spec.id,
                    "available_student_tasks": avail,
                    "message": msg,
                }
                captured_map[spec.id] = []
                continue

            task_params = resolved_params.get(spec.id) if (task.params or has_user_params) else None
            try:
                stu_res, captured = _invoke_exercise_fn(
                    task.fn,
                    trace=trace,
                    lang=lang,
                    params=task_params,
                )
            except (StudentTodoError, NotImplementedError) as exc:
                hint = (
                    (getattr(exc, "hint_en", "") or task.hint_en)
                    if lang == "en"
                    else (getattr(exc, "hint_zh", "") or task.hint_zh)
                )
                records[spec.id] = {
                    "status": "INCOMPLETE",
                    "exercise_id": spec.id,
                    "stub_file": task.stub_file,
                    "todo_fn": task.todo_fn_name,
                    "equations": list(spec.equations),
                    "expected_contract": getattr(exc, "expected_contract", ""),
                    "hint": hint,
                }
                captured_map[spec.id] = []
                continue
            except Exception as exc:  # noqa: BLE001 — isolate arbitrary student runtime errors cleanly
                err_details = _extract_runtime_error_details(exc, stub_file=task.stub_file)
                records[spec.id] = {
                    "status": "RUNTIME_ERROR",
                    "exercise_id": spec.id,
                    "stub_file": task.stub_file,
                    "todo_fn": task.todo_fn_name,
                    "equations": list(spec.equations),
                    **err_details,
                    "hint": task.hint(lang),
                }
                captured_map[spec.id] = []
                continue

            captured_map[spec.id] = captured

            if not check_student:
                records[spec.id] = {
                    "status": "OK",
                    "exercise_id": spec.id,
                    "stub_file": task.stub_file,
                    "todo_fn": task.todo_fn_name,
                    "equations": list(spec.equations),
                    "result": stu_res,
                }
                continue

            # Silent in-memory reference oracle execution for redacted comparison
            if task.ref_param_fn is not None:
                ref_res, _ = _invoke_exercise_fn(
                    task.ref_param_fn,
                    trace=False,
                    lang=lang,
                    params=task_params,
                )
            else:
                ref_res, _ = _invoke_exercise_fn(spec.fn, trace=False, lang=lang)

            status, issues = _compare_student_to_ref(
                stu_res,
                ref_res,
                rtol=task.rtol,
                atol=task.atol,
                lang=lang,
            )
            if status == "PASS":
                records[spec.id] = {
                    "status": "PASS",
                    "exercise_id": spec.id,
                    "stub_file": task.stub_file,
                    "todo_fn": task.todo_fn_name,
                    "equations": list(spec.equations),
                }
            else:
                records[spec.id] = {
                    "status": status,
                    "exercise_id": spec.id,
                    "stub_file": task.stub_file,
                    "todo_fn": task.todo_fn_name,
                    "equations": list(spec.equations),
                    "issues": issues,
                    "hint": task.hint(lang),
                }

        if check_student:
            self.last_exit_code = (
                0
                if (selected and all(records[s.id]["status"] == "PASS" for s in selected))
                else 1
            )
        else:
            self.last_exit_code = (
                0
                if (selected and all(records[s.id]["status"] != "NO_STUDENT_STUB" for s in selected))
                else 1
            )

        if quiet:
            return records

        if as_json:
            out.write(
                json.dumps(
                    to_jsonable(records),
                    cls=ExerciseJSONEncoder,
                    allow_nan=False,
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n"
            )
            return records

        title = self.chapter_title(lang)
        mode_tag = "Student Check" if check_student else "Student Mode"
        if lang == "en":
            banner = f"{title} ({self.chapter_id}) — {mode_tag} ({len(selected)} task(s))"
        else:
            tag_zh = "学生实现校验" if check_student else "学生实验模式"
            banner = f"{title} ({self.chapter_id}) — {tag_zh}（共 {len(selected)} 项）"
        rule = "=" * max(76, _display_width(banner))
        blocks: list[str] = [rule, banner, rule]
        if not selected:
            blocks.append(
                "  No student tasks matched the selected filter."
                if lang == "en"
                else "  没有匹配筛选条件的学生实验任务。"
            )
        else:
            for spec in selected:
                blocks.append("")
                blocks.append(
                    self._format_student_card(
                        spec,
                        records[spec.id],
                        lang=lang,
                        trace=trace,
                        captured_trace=captured_map[spec.id],
                    )
                )
            blocks.append("")
            blocks.append(rule)
            n_pass = sum(1 for s in selected if records[s.id]["status"] == "PASS")
            if check_student:
                if lang == "en":
                    blocks.append(f"Check summary: {n_pass}/{len(selected)} task(s) passed.")
                else:
                    blocks.append(f"校验汇总：{n_pass}/{len(selected)} 项任务通过。")
            else:
                if lang == "en":
                    blocks.append(f"Completed {len(selected)} student task(s).")
                else:
                    blocks.append(f"已运行 {len(selected)} 项学生任务。")
        out.write("\n".join(blocks) + "\n")
        return records

    def run(self, argv: Sequence[str] | None = None) -> dict[str, Any]:
        """Parse CLI arguments, execute selected exercises, render output, and return results."""
        self.last_exit_code = 0
        raw_argv = list(argv) if argv is not None else sys.argv[1:]
        parser = self.build_parser()
        args = parser.parse_args(list(argv) if argv is not None else None)

        lang: str = args.lang
        effective_mode: str = args.mode
        if args.check_student:
            if _explicit_mode_ref(raw_argv):
                msg = (
                    "不能同时指定 --mode ref 和 --check-student。请去掉 --mode ref 或改用 --mode student --check-student。"
                    if lang == "zh"
                    else "Cannot combine --mode ref with --check-student. Omit --mode ref or use --mode student --check-student."
                )
                parser.error(msg)
            effective_mode = "student"

        tier_filter = self._parse_tier_tokens(args.tier, parser, lang)
        raw_param_pairs = self._parse_raw_params(args.param, parser, lang)

        need_student_tasks = (effective_mode == "student") or args.check_student or bool(raw_param_pairs)
        student_tasks = self._get_student_tasks() if need_student_tasks else {}

        if effective_mode == "student" and not args.exercise:
            selected = [s for s in self.specs if s.id in student_tasks]
            if tier_filter is not None:
                selected = [s for s in selected if s.tier in tier_filter]
        else:
            selected = self._resolve_selected_specs(args.exercise, tier_filter, parser, lang)

        # In --check-student mode with explicit --exercise, reject IDs without student stubs
        if args.check_student and args.exercise:
            missing_stubs = [s.id for s in selected if s.id not in student_tasks]
            if missing_stubs:
                avail = ", ".join(student_tasks.keys()) if student_tasks else "(none)"
                bad_str = ", ".join(missing_stubs)
                msg = (
                    f"以下练习没有学生填空模板：{bad_str}。本章可用学生任务：{avail}"
                    if lang == "zh"
                    else f"No student stub registered for: {bad_str}. Available student tasks in {self.chapter_id}: {avail}"
                )
                parser.error(msg)

        out = self._out()

        if args.list:
            if not args.quiet:
                if effective_mode == "student":
                    if args.as_json:
                        payload = self._format_student_list_json(lang, selected, student_tasks)
                        out.write(
                            json.dumps(
                                to_jsonable(payload),
                                cls=ExerciseJSONEncoder,
                                indent=2,
                                ensure_ascii=False,
                                allow_nan=False,
                            )
                            + "\n"
                        )
                    else:
                        out.write(self._format_student_list(lang, selected, student_tasks) + "\n")
                else:
                    if args.as_json:
                        payload = self._format_list_json(lang, selected)
                        out.write(
                            json.dumps(
                                to_jsonable(payload),
                                cls=ExerciseJSONEncoder,
                                indent=2,
                                ensure_ascii=False,
                                allow_nan=False,
                            )
                            + "\n"
                        )
                    else:
                        out.write(self.format_list(lang=lang, specs=selected) + "\n")
            return {}

        resolved_params = (
            self._resolve_params_by_exercise(
                raw_param_pairs, selected, student_tasks, effective_mode, parser, lang
            )
            if (raw_param_pairs or effective_mode == "student")
            else {}
        )

        if effective_mode == "student":
            return self._run_student_mode(
                selected=selected,
                student_tasks=student_tasks,
                resolved_params=resolved_params,
                has_user_params=bool(raw_param_pairs),
                check_student=bool(args.check_student),
                lang=lang,
                trace=args.trace,
                as_json=args.as_json,
                quiet=args.quiet,
                out=out,
            )

        results: dict[str, Any] = {}
        captured_map: dict[str, list[str]] = {}
        for spec in selected:
            if raw_param_pairs:
                task = student_tasks[spec.id]
                assert task.ref_param_fn is not None
                res, captured = _invoke_exercise_fn(
                    task.ref_param_fn,
                    trace=args.trace,
                    lang=lang,
                    params=resolved_params.get(spec.id, {}),
                )
            else:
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
        """CLI entrypoint wrapper returning exit status ``self.last_exit_code``."""
        self.run(argv)
        return self.last_exit_code


def run_chapter_cli(
    chapter_id: str,
    title_zh: str,
    title_en: str,
    specs: Sequence[ExerciseSpec],
    argv: Sequence[str] | None = None,
    *,
    stream: TextIO | None = None,
    err_stream: TextIO | None = None,
    student_tasks: Mapping[str, StudentTaskSpec] | None = None,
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
    student_tasks:
        Optional mapping of ``exercise_id -> StudentTaskSpec`` overriding lazy
        discovery of ``codes.chapters.<chapter_id>.student``.
    """
    cli = ChapterCLI(
        chapter_id=chapter_id,
        title_zh=title_zh,
        title_en=title_en,
        specs=specs,
        stream=stream,
        err_stream=err_stream,
        student_tasks=student_tasks,
    )
    return cli.run(argv)
