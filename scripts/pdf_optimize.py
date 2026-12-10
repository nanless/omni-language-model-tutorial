"""Lossless PDF size optimization helpers (ported from sister book build pipeline).

Applies:
1. Lossless /Indexed 8-bit palette conversion (for <=256 unique RGB colors) and
   optimal raw vs PNG Up (/Predictor 12) + zlib level-9 recompression on 8-bit
   /DeviceRGB, /DeviceGray, and [/ICCBased ...] raster images.
2. Vector glyph Form XObject deduplication (/FmM*) for repeated MathJax SVG paths.
3. Flate level-9 page content stream compression.
4. ISO 32000-1 lossless compressed /ObjStm and /XRef streams.
"""
from __future__ import annotations

import collections
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
import io
import math
import struct
import zlib

from pypdf.generic import (
    ArrayObject,
    BooleanObject,
    ByteStringObject,
    ContentStream,
    DictionaryObject,
    EncodedStreamObject,
    FloatObject,
    IndirectObject,
    NameObject,
    NumberObject,
    StreamObject,
)


@lru_cache(maxsize=65536)
def _format_round_trip_float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("PDF operands must be finite")
    result = format(Decimal(repr(value)), "f")
    result = result if "." in result else result + ".0"
    if len(result) > 47:
        raise ValueError("PDF decimal exceeds the paired reader numeric-token limit")
    return result


@lru_cache(maxsize=1)
def _pdf_round_trip_float_type():
    class RoundTripFloat(FloatObject):
        def myrepr(self):
            return _format_round_trip_float(float(self))

    return RoundTripFloat


def _serialize_numeric_path_ops(operations) -> bytes:
    """Bit-identical fast serializer for pure numeric path ops (m/l/c/v/y/re/h)."""
    parts: list[bytes] = []
    for operands, operator in operations:
        if operands:
            for val in operands:
                if isinstance(val, FloatObject):
                    parts.append(_format_round_trip_float(float(val)).encode("ascii"))
                else:
                    parts.append(str(int(val)).encode("ascii"))
                parts.append(b" ")
        parts.append(operator)
        parts.append(b"\n")
    return b"".join(parts)


def pdf_content_bytes_losslessly(operations, pdf) -> bytes:
    RoundTripFloat = _pdf_round_trip_float_type()

    def preserve(value):
        if isinstance(value, FloatObject):
            return RoundTripFloat(float(value))
        if isinstance(value, ArrayObject):
            return ArrayObject([preserve(item) for item in value])
        if isinstance(value, DictionaryObject):
            return DictionaryObject({key: preserve(item) for key, item in value.items()})
        if isinstance(value, list):
            return [preserve(item) for item in value]
        if isinstance(value, dict):
            return {key: preserve(item) for key, item in value.items()}
        return value

    stream = ContentStream(None, pdf)
    stream.operations = [(preserve(operands), operator) for operands, operator in operations]
    return stream.get_data()


def preserve_pdf_float_values(writer) -> None:
    RoundTripFloat = _pdf_round_trip_float_type()
    visited: set[int] = set()
    replacements: dict[int, FloatObject] = {}

    def preserve(value):
        if isinstance(value, FloatObject):
            identity = id(value)
            if identity not in replacements:
                replacement = RoundTripFloat(float(value))
                reference = getattr(value, "indirect_reference", None)
                if reference is not None:
                    replacement.indirect_reference = reference
                replacements[identity] = replacement
            return replacements[identity]
        if isinstance(value, IndirectObject):
            if value.pdf is not writer:
                raise ValueError("PDF references must be cloned into the writer before serialization")
            return value
        if isinstance(value, (ArrayObject, DictionaryObject)):
            identity = id(value)
            if identity in visited:
                return value
            visited.add(identity)
            if isinstance(value, DictionaryObject):
                for key, child in list(value.items()):
                    replacement = preserve(child)
                    if replacement is not child:
                        value[key] = replacement
            else:
                for index, child in enumerate(value):
                    replacement = preserve(child)
                    if replacement is not child:
                        value[index] = replacement
        return value

    for index, value in enumerate(writer._objects):
        writer._objects[index] = preserve(value)
    if getattr(writer, "_ID", None) is not None:
        preserve(writer._ID)


def recompress_pdf_images_losslessly(writer) -> tuple[int, int]:
    """Losslessly recompress 8-bit raster /Image XObjects (including <=256-color /Indexed conversion).

    - Supports ``/DeviceRGB``, ``/DeviceGray``, and ``[/ICCBased <profile_ref>]`` (``/N`` in ``{1, 3}``).
    - When a 3-channel RGB image has ``<= 256`` unique RGB triples (and default ``/Decode`` without
      array ``/Mask``), converts it losslessly (bit-identical pixels, unchanged dimensions/DPI,
      unchanged base color space) into ``[/Indexed base_cs (N-1) <palette>]`` 8-bit indexed color.
    - Selects the smaller of raw ``zlib(..., 9)`` vs PNG Up ``/Predictor 12`` + ``zlib(..., 9)``.
    """
    import numpy as np

    def _compress_flate_best(
        arr_2d: "np.ndarray",
        img_width: int,
        n_colors: int,
    ) -> tuple[bytes, DictionaryObject | None]:
        raw_comp = zlib.compress(arr_2d.tobytes(), 9)
        row_stride = img_width * n_colors
        img_height = int(arr_2d.shape[0])
        up = np.empty((img_height, row_stride + 1), dtype=np.uint8)
        up[:, 0] = 2
        up[0, 1:] = arr_2d[0]
        if img_height > 1:
            np.subtract(arr_2d[1:], arr_2d[:-1], out=up[1:, 1:], casting="unsafe")
        up_comp = zlib.compress(up.tobytes(), 9)
        if len(up_comp) + 88 < len(raw_comp):
            parms = DictionaryObject({
                NameObject("/Predictor"): NumberObject(12),
                NameObject("/Colors"): NumberObject(n_colors),
                NameObject("/BitsPerComponent"): NumberObject(8),
                NameObject("/Columns"): NumberObject(img_width),
            })
            return up_comp, parms
        return raw_comp, None

    saved_bytes = 0
    updated_count = 0
    for idx, obj in enumerate(writer._objects):
        if not isinstance(obj, StreamObject) or obj.get("/Subtype") != "/Image":
            continue
        if obj.get("/DecodeParms") is not None or obj.get("/SMaskInData") is not None:
            continue
        flt = obj.get("/Filter")
        if flt not in (None, "/FlateDecode", [NameObject("/FlateDecode")]):
            continue
        bpc = obj.get("/BitsPerComponent")
        width = obj.get("/Width")
        height = obj.get("/Height")
        if bpc != 8 or not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            continue
        if "/ColorSpace" not in obj:
            continue
        raw_cs = obj.raw_get("/ColorSpace")
        cs = obj.get("/ColorSpace")
        base_cs_for_indexed = None
        if cs == "/DeviceRGB":
            colors = 3
            base_cs_for_indexed = NameObject("/DeviceRGB")
        elif cs == "/DeviceGray":
            colors = 1
        elif isinstance(cs, (list, ArrayObject)) and len(cs) == 2 and cs[0] == "/ICCBased":
            icc_ref = cs[1]
            icc_obj = icc_ref.get_object() if hasattr(icc_ref, "get_object") else icc_ref
            icc_n = icc_obj.get("/N") if isinstance(icc_obj, DictionaryObject) else None
            if icc_n == 3:
                colors = 3
                base_cs_for_indexed = (
                    raw_cs
                    if isinstance(raw_cs, IndirectObject)
                    else ArrayObject([NameObject("/ICCBased"), icc_ref])
                )
            elif icc_n == 1:
                colors = 1
            else:
                continue
        else:
            continue

        raw_pixels = obj.get_data()
        stride = width * colors
        if len(raw_pixels) != stride * height:
            continue
        old_encoded = getattr(obj, "_data", None)
        old_len = (
            len(old_encoded)
            if isinstance(old_encoded, (bytes, bytearray)) and flt is not None
            else len(zlib.compress(raw_pixels, 6))
        )
        arr = np.frombuffer(raw_pixels, dtype=np.uint8).reshape(height, stride)

        new_cs: ArrayObject | None = None
        compressed, decode_parms = _compress_flate_best(arr, width, colors)
        wire_cost = len(compressed) + (88 if decode_parms is not None else 0)

        if (
            colors == 3
            and base_cs_for_indexed is not None
            and obj.get("/Decode") is None
            and not isinstance(obj.get("/Mask"), (list, ArrayObject))
        ):
            rgb = arr.reshape(-1, 3)
            n_pixels = int(rgb.shape[0])
            may_fit_palette = True
            if n_pixels > 8192:
                sample_step = max(1, n_pixels // 4096)
                sub = rgb[::sample_step].astype(np.uint32)
                sub_packed = (sub[:, 0] << 16) | (sub[:, 1] << 8) | sub[:, 2]
                if int(np.unique(sub_packed).size) > 256:
                    may_fit_palette = False
            if may_fit_palette:
                rgb32 = rgb.astype(np.uint32)
                packed = (rgb32[:, 0] << 16) | (rgb32[:, 1] << 8) | rgb32[:, 2]
                uniq, inv = np.unique(packed, return_inverse=True)
                n_uniq = int(uniq.size)
                if 1 <= n_uniq <= 256:
                    pal = np.empty((n_uniq, 3), dtype=np.uint8)
                    pal[:, 0] = (uniq >> 16) & 0xFF
                    pal[:, 1] = (uniq >> 8) & 0xFF
                    pal[:, 2] = uniq & 0xFF
                    palette_bytes = pal.tobytes()
                    indices = inv.astype(np.uint8).reshape(height, width)
                    idx_comp, idx_parms = _compress_flate_best(indices, width, 1)
                    idx_wire = (
                        len(idx_comp)
                        + 2 * len(palette_bytes)
                        + 32
                        + (88 if idx_parms is not None else 0)
                    )
                    if idx_wire < wire_cost:
                        new_cs = ArrayObject([
                            NameObject("/Indexed"),
                            base_cs_for_indexed,
                            NumberObject(n_uniq - 1),
                            ByteStringObject(palette_bytes),
                        ])
                        compressed = idx_comp
                        decode_parms = idx_parms
                        wire_cost = idx_wire

        if wire_cost < old_len:
            encoded = EncodedStreamObject()
            for k, v in obj.items():
                if k not in ("/Length", "/Filter", "/DecodeParms"):
                    encoded[NameObject(k)] = v
            if new_cs is not None:
                encoded[NameObject("/ColorSpace")] = new_cs
            encoded._data = compressed
            encoded[NameObject("/Filter")] = NameObject("/FlateDecode")
            if decode_parms is not None:
                encoded[NameObject("/DecodeParms")] = decode_parms
            encoded[NameObject("/Length")] = NumberObject(len(compressed))
            encoded.indirect_reference = obj.indirect_reference or IndirectObject(idx + 1, 0, writer)
            writer._objects[idx] = encoded
            saved_bytes += old_len - wire_cost
            updated_count += 1
    return updated_count, saved_bytes


def deduplicate_pdf_vector_glyphs(writer) -> int:
    """Factor complete, contiguous closed painted paths into shared /Form XObjects."""
    path_ops = {b"m": 2, b"l": 2, b"c": 6, b"v": 4, b"y": 4, b"re": 4, b"h": 0}
    end_ops = {b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*", b"n"}

    def bounds(operations, padding):
        points = []
        for operands, operator in operations:
            if len(operands) != path_ops[operator]:
                return None
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in operands
            ):
                return None
            values = list(map(float, operands))
            if operator == b"re":
                x, y, width, height = values
                points.extend(((x, y), (x + width, y + height)))
            else:
                points.extend(zip(values[0::2], values[1::2]))
        if not points or not all(math.isfinite(v) for point in points for v in point):
            return None
        xs, ys = zip(*points)
        box = [min(xs) - padding, min(ys) - padding, max(xs) + padding, max(ys) + padding]
        return box if all(math.isfinite(value) for value in box) else None

    def finite_number(value, lower):
        return (
            float(value)
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= lower
            else None
        )

    def serialized(operations):
        return _serialize_numeric_path_ops(operations)

    def inherited(page, name, default=None):
        node, seen = page, set()
        while isinstance(node, dict):
            if id(node) in seen:
                raise ValueError("cyclic PDF page inheritance")
            seen.add(id(node))
            if name in node:
                value = node[name]
                return value.get_object() if hasattr(value, "get_object") else value
            node = node.get("/Parent")
            node = node.get_object() if hasattr(node, "get_object") else node
        return default

    def exact_number(value):
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return Fraction(value)
        return None

    budget = Fraction(2**24)
    relative_rounding = Fraction(1, 2**23)
    subnormal_rounding = Fraction(1, 2**149)

    def enclosed(low, high, translation_scale=0):
        if max(abs(low), abs(high)) > budget:
            return None
        error = max(abs(low), abs(high), translation_scale) * relative_rounding + subnormal_rounding
        result = low - error, high + error
        if max(map(abs, result)) > budget:
            return None
        result = (
            Fraction(math.nextafter(float(result[0]), -math.inf)),
            Fraction(math.nextafter(float(result[1]), math.inf)),
        )
        return result if max(map(abs, result)) <= budget else None

    @lru_cache(maxsize=65536)
    def _number_interval_cached(value: float):
        number = Fraction(value)
        if abs(number) > budget:
            return None
        return (number, number) if number == 0 else enclosed(number, number)

    def number_interval(value):
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return _number_interval_cached(float(value))
        return None

    def multiply(left, right):
        if left is None or right is None:
            return None
        if left == (0, 0) or right == (0, 0):
            return Fraction(0), Fraction(0)
        products = [a * b for a in left for b in right]
        return enclosed(min(products), max(products))

    def translate(product, offset, page_scale):
        if product is None or offset is None:
            return None
        return enclosed(product[0] + offset[0], product[1] + offset[1], page_scale)

    def concatenate_axis_transform(transform, operands, page_scale):
        if transform is None or len(operands) != 6:
            return None
        numbers = [number_interval(value) for value in operands]
        if any(value is None for value in numbers):
            return None
        aa, bb, cc, dd, ee, ff = numbers
        if bb != (0, 0) or cc != (0, 0):
            return None
        a, d, e, f = transform
        result = (
            multiply(a, aa),
            multiply(d, dd),
            translate(multiply(a, ee), e, page_scale),
            translate(multiply(d, ff), f, page_scale),
        )
        if any(value is None for value in result):
            return None
        if any(low <= 0 <= high for low, high in result[:2]):
            return None
        return result

    def visible_page_bounds(media_box, transform):
        if transform is None or not isinstance(media_box, (list, tuple)) or len(media_box) != 4:
            return None
        values = [number_interval(value) for value in media_box]
        if any(value is None for value in values):
            return None
        left, bottom, right, top = values
        if left[1] >= right[0] or bottom[1] >= top[0]:
            return None
        a, d, e, f = transform
        if any(low <= 0 <= high for low, high in (a, d)):
            return None
        xx = [(x - offset) / scale for x in (left[0], right[1]) for offset in e for scale in a]
        yy = [(y - offset) / scale for y in (bottom[0], top[1]) for offset in f for scale in d]
        box = [
            math.floor(min(xx)) - 1,
            math.floor(min(yy)) - 1,
            math.ceil(max(xx)) + 1,
            math.ceil(max(yy)) + 1,
        ]
        return box if max(map(abs, box)) <= 2**24 else None

    counts: collections.Counter = collections.Counter()
    boxes = {}
    pages = []
    path_operations = {}
    reserved_names: set[str] = set()

    for page in writer.pages:
        resources = inherited(page, "/Resources", DictionaryObject())
        if not isinstance(resources, dict):
            continue
        xobjects = resources.get("/XObject", DictionaryObject())
        xobjects = xobjects.get_object() if hasattr(xobjects, "get_object") else xobjects
        if not isinstance(xobjects, dict):
            continue
        reserved_names.update(map(str, xobjects))
        content = page.get_contents()
        if content is None:
            continue
        tokens, pending, uninterrupted = [], [], True
        width, miter, stroke_adjust, state_stack = 1.0, 10.0, False, []
        transform = (
            (Fraction(1), Fraction(1)),
            (Fraction(1), Fraction(1)),
            (Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0)),
        )
        media_box = inherited(page, "/MediaBox")
        media_values = [exact_number(value) for value in media_box] if isinstance(media_box, list) else []
        page_scale = max(map(abs, media_values)) if len(media_values) == 4 and None not in media_values else budget + 1
        if page_scale > budget:
            transform = None
        for operation in ContentStream(content, writer).operations:
            operands, operator = operation
            if operator == b"q":
                state_stack.append((width, miter, stroke_adjust, transform))
            elif operator == b"Q":
                width, miter, stroke_adjust, transform = (
                    state_stack.pop() if state_stack else (None, None, None, None)
                )
            elif operator == b"cm":
                transform = concatenate_axis_transform(transform, operands, page_scale)
            elif operator == b"w":
                width = finite_number(operands[0], 0) if len(operands) == 1 else None
            elif operator == b"M":
                miter = finite_number(operands[0], 1) if len(operands) == 1 else None
            elif operator == b"gs":
                states = resources.get("/ExtGState", DictionaryObject()).get_object()
                state = states.get(operands[0]) if isinstance(states, dict) and len(operands) == 1 else None
                state = state.get_object() if state is not None else None
                if not isinstance(state, dict):
                    width, miter, stroke_adjust = None, None, None
                else:
                    if "/LW" in state:
                        width = finite_number(state["/LW"], 0)
                    if "/ML" in state:
                        miter = finite_number(state["/ML"], 1)
                    if "/SA" in state:
                        adjustment = state["/SA"]
                        stroke_adjust = adjustment.value if isinstance(adjustment, BooleanObject) else None
            if operator in path_ops:
                pending.append(operation)
            elif pending and operator in end_ops:
                supported_paint = operator in (b"f", b"f*")
                if (
                    operator in (b"B", b"B*")
                    and width is not None
                    and width > 0
                    and miter is not None
                    and stroke_adjust is False
                ):
                    supported_paint = True
                if (
                    operator == b"S"
                    and uninterrupted
                    and width is not None
                    and miter is not None
                    and stroke_adjust in (True, False)
                ):
                    supported_paint = True
                valid_geometry = bounds(pending, 0.0) if uninterrupted and supported_paint else None
                bbox = visible_page_bounds(media_box, transform) if valid_geometry is not None else None
                if (
                    supported_paint
                    and pending[0][1] in (b"m", b"re")
                    and pending[-1][1] == b"h"
                    and bbox is not None
                ):
                    geometry = serialized(pending)
                    key = (geometry, operator)
                    path_operations.setdefault(key, pending + [operation])
                    tokens.append(("PATH", key))
                    counts[key] += 1
                    if key in boxes:
                        previous = boxes[key]
                        bbox = [
                            min(previous[0], bbox[0]),
                            min(previous[1], bbox[1]),
                            max(previous[2], bbox[2]),
                            max(previous[3], bbox[3]),
                        ]
                    boxes[key] = bbox
                else:
                    tokens.extend(("RAW", value) for value in pending)
                    tokens.append(("RAW", operation))
                pending, uninterrupted = [], True
            elif pending:
                pending.append(operation)
                uninterrupted = False
            else:
                tokens.append(("RAW", operation))
        tokens.extend(("RAW", value) for value in pending)
        pages.append((page, resources, xobjects, tokens))

    eligible = sorted(
        (key for key, count in counts.items() if count >= 3 and len(key[0]) * count >= 400),
        key=lambda key: (-counts[key], key),
    )
    if not eligible:
        return 0
    forms, names, next_name = {}, {}, 1
    for key in eligible:
        while f"/FmM{next_name}" in reserved_names:
            next_name += 1
        name = f"/FmM{next_name}"
        reserved_names.add(name)
        next_name += 1
        geometry, paint = key
        compressed = zlib.compress(geometry + paint + b"\n", 9)
        form = EncodedStreamObject()
        form._data = compressed
        form.update({
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Form"),
            NameObject("/FormType"): NumberObject(1),
            NameObject("/BBox"): ArrayObject([_pdf_round_trip_float_type()(v) for v in boxes[key]]),
            NameObject("/Resources"): DictionaryObject(),
            NameObject("/Filter"): NameObject("/FlateDecode"),
            NameObject("/Length"): NumberObject(len(compressed)),
        })
        forms[key], names[key] = writer._add_object(form), name

    for page, resources, xobjects, tokens in pages:
        operations, used = [], {}
        for kind, *values in tokens:
            if kind == "RAW":
                operations.append(values[0])
            elif values[0] in forms:
                key = values[0]
                used[NameObject(names[key])] = forms[key]
                operations.append(([NameObject(names[key])], b"Do"))
            else:
                operations.extend(path_operations[values[0]])
        if not used:
            continue
        new_resources, new_xobjects = DictionaryObject(resources), DictionaryObject(xobjects)
        new_xobjects.update(used)
        new_resources[NameObject("/XObject")] = new_xobjects
        page[NameObject("/Resources")] = new_resources
        compressed = zlib.compress(pdf_content_bytes_losslessly(operations, writer), 9)
        encoded = EncodedStreamObject()
        encoded._data = compressed
        encoded[NameObject("/Filter")] = NameObject("/FlateDecode")
        encoded[NameObject("/Length")] = NumberObject(len(compressed))
        page[NameObject("/Contents")] = writer._add_object(encoded)
    return len(forms)


def compress_pdf_page_streams_losslessly(writer) -> None:
    page_content_ids: set[int] = set()
    for page in writer.pages:
        if "/Contents" not in page:
            continue
        ref = page.raw_get("/Contents")
        if hasattr(ref, "idnum"):
            page_content_ids.add(ref.idnum)
        elif isinstance(ref, list):
            for item in ref:
                if hasattr(item, "idnum"):
                    page_content_ids.add(item.idnum)

    for idx, obj in enumerate(writer._objects):
        idnum = idx + 1
        if idnum not in page_content_ids or not isinstance(obj, StreamObject):
            continue
        flt = obj.get("/Filter")
        if flt not in (None, "/FlateDecode", [NameObject("/FlateDecode")]) or obj.get("/DecodeParms") is not None:
            continue
        raw = obj.get_data()
        compressed = zlib.compress(raw, 9)
        old_encoded = getattr(obj, "_data", None)
        if not isinstance(old_encoded, (bytes, bytearray)) or flt is None or len(compressed) < len(old_encoded):
            encoded = EncodedStreamObject()
            for k, v in obj.items():
                if k not in ("/Length", "/Filter", "/DecodeParms"):
                    encoded[NameObject(k)] = v
            encoded._data = compressed
            encoded[NameObject("/Filter")] = NameObject("/FlateDecode")
            encoded[NameObject("/Length")] = NumberObject(len(compressed))
            encoded.indirect_reference = obj.indirect_reference or IndirectObject(idnum, 0, writer)
            writer._objects[idx] = encoded


def write_pdf_with_object_streams(writer, out_stream, *, chunk_size: int = 200) -> dict[str, int]:
    """Optimize writer losslessly and serialize with ISO 32000-1 /ObjStm and /XRef streams."""
    writer._resolve_links()
    img_count, img_saved = recompress_pdf_images_losslessly(writer)
    n_forms = deduplicate_pdf_vector_glyphs(writer)
    compress_pdf_page_streams_losslessly(writer)
    writer.compress_identical_objects(remove_duplicates=False, remove_unreferenced=True)
    preserve_pdf_float_values(writer)

    protected_ids: set[int] = set()
    root_ref = writer.root_object.indirect_reference
    if root_ref is not None:
        protected_ids.add(root_ref.idnum)
    info_obj = getattr(writer, "_info", None)
    info_ref = getattr(info_obj, "indirect_reference", None) if info_obj is not None else None
    if info_ref is not None:
        protected_ids.add(info_ref.idnum)
    doc_id = getattr(writer, "_ID", None)
    if doc_id is not None and getattr(doc_id, "indirect_reference", None) is not None:
        protected_ids.add(doc_id.indirect_reference.idnum)
    encrypt_entry = getattr(writer, "_encrypt_entry", None)
    if encrypt_entry is not None and getattr(encrypt_entry, "indirect_reference", None) is not None:
        protected_ids.add(encrypt_entry.indirect_reference.idnum)

    packable = []
    top_level = []
    for idx, obj in enumerate(writer._objects):
        idnum = idx + 1
        if obj is None:
            continue
        if (
            idnum in protected_ids
            or isinstance(obj, StreamObject)
            or (isinstance(obj, DictionaryObject) and obj.get("/Type") in ("/Pages", "/Page", "/Catalog"))
        ):
            top_level.append((idnum, obj))
        else:
            packable.append((idnum, obj))

    next_id = len(writer._objects) + 1
    obj_streams = []
    for start in range(0, len(packable), chunk_size):
        batch = packable[start:start + chunk_size]
        header_parts = []
        body_buf = io.BytesIO()
        batch_ids = []
        for idnum, obj in batch:
            offset = body_buf.tell()
            header_parts.append(f"{idnum} {offset} ".encode("ascii"))
            obj.write_to_stream(body_buf)
            body_buf.write(b"\n")
            batch_ids.append(idnum)
        header_bytes = b"".join(header_parts)
        comp_stm = zlib.compress(header_bytes + body_buf.getvalue(), 9)
        ostm = EncodedStreamObject()
        ostm._data = comp_stm
        ostm[NameObject("/Type")] = NameObject("/ObjStm")
        ostm[NameObject("/N")] = NumberObject(len(batch))
        ostm[NameObject("/First")] = NumberObject(len(header_bytes))
        ostm[NameObject("/Filter")] = NameObject("/FlateDecode")
        ostm[NameObject("/Length")] = NumberObject(len(comp_stm))
        ostm_id = next_id
        next_id += 1
        obj_streams.append((ostm_id, ostm, batch_ids))

    xref_id = next_id
    total_size = xref_id + 1
    xref_entries = {0: (0, 0, 65535)}

    pdf_header = getattr(writer, "pdf_header", "%PDF-1.7")
    if not isinstance(pdf_header, str) or pdf_header < "%PDF-1.5":
        pdf_header = "%PDF-1.7"
    out_stream.write(pdf_header.encode("ascii") + b"\n%\xe2\xe3\xcf\xd3\n")

    for idnum, obj in top_level:
        xref_entries[idnum] = (1, out_stream.tell(), 0)
        out_stream.write(f"{idnum} 0 obj\n".encode("ascii"))
        obj.write_to_stream(out_stream)
        out_stream.write(b"\nendobj\n")

    for ostm_id, ostm, batch_ids in obj_streams:
        xref_entries[ostm_id] = (1, out_stream.tell(), 0)
        out_stream.write(f"{ostm_id} 0 obj\n".encode("ascii"))
        ostm.write_to_stream(out_stream)
        out_stream.write(b"\nendobj\n")
        for idx_in_stm, member_id in enumerate(batch_ids):
            xref_entries[member_id] = (2, ostm_id, idx_in_stm)

    xref_offset = out_stream.tell()
    xref_entries[xref_id] = (1, xref_offset, 0)

    xref_raw = bytearray()
    for idnum in range(total_size):
        entry = xref_entries.get(idnum, (0, 0, 65535))
        xref_raw.extend(struct.pack(">BIH", entry[0], entry[1], entry[2]))
    xref_comp = zlib.compress(bytes(xref_raw), 9)

    xref_stm = EncodedStreamObject()
    xref_stm._data = xref_comp
    xref_stm[NameObject("/Type")] = NameObject("/XRef")
    xref_stm[NameObject("/Size")] = NumberObject(total_size)
    xref_stm[NameObject("/W")] = ArrayObject([NumberObject(1), NumberObject(4), NumberObject(2)])
    xref_stm[NameObject("/Root")] = root_ref
    if info_ref is not None:
        xref_stm[NameObject("/Info")] = info_ref
    if doc_id is not None:
        xref_stm[NameObject("/ID")] = doc_id
    xref_stm[NameObject("/Filter")] = NameObject("/FlateDecode")
    xref_stm[NameObject("/Length")] = NumberObject(len(xref_comp))

    out_stream.write(f"{xref_id} 0 obj\n".encode("ascii"))
    xref_stm.write_to_stream(out_stream)
    out_stream.write(f"\nendobj\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii"))
    return {"images_recompressed": img_count, "image_bytes_saved": img_saved, "forms_deduplicated": n_forms}
